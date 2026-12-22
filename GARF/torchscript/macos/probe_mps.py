"""T-019 E003: MPS 연산 점검 (자동 CPU fallback 끔).

1) 연산 단위: garf_ts.py가 쓰는 연산을 MPS에서 CPU 결과와 비교
2) 단계 단위: 원본 garf_ts(eager)를 MPS로 옮겨 normalize → encode → sample → to_matrix 순서로 실행.
   실패한 단계는 오류를 기록하고, 그 단계만 CPU에서 계산해 다음 단계로 넘긴다(어느 연산이 막히는지 찾기 위함).

실행 (저장소 최상위):
  PYTORCH_ENABLE_MPS_FALLBACK=0 python GARF/torchscript/macos/probe_mps.py \
      --ckpt GARF/runs/saved_model/t015_e006/best_raw.ckpt \
      --sample GARF/runs/torchscript/macos/t015_e006/sample --out GARF/runs/torchscript/macos/t015_e006/e003_probe.json
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from weights import load_ckpt  # noqa: E402


def err_text(e):
    return f'{type(e).__name__}: {str(e).splitlines()[0][:300]}'


def cmp(a, b):
    """MPS 결과 a와 CPU 결과 b 비교."""
    a = a.detach().cpu()
    b = b.detach().cpu()
    if a.dtype != b.dtype or a.shape != b.shape:
        return {'same_shape_dtype': False, 'a': f'{a.dtype}{list(a.shape)}', 'b': f'{b.dtype}{list(b.shape)}'}
    if a.dtype in (torch.bool, torch.int64, torch.int32):
        return {'exact': bool(torch.equal(a, b))}
    d = (a.double() - b.double()).abs()
    return {'max_abs': float(d.max()), 'rel_mae': float(d.mean() / b.double().abs().mean().clamp_min(1e-30))}


def op_tests():
    g = torch.Generator().manual_seed(0)
    n = 5000
    grid = torch.randint(0, 200, (n, 3), generator=g)
    keys = torch.randint(0, 1 << 40, (n,), generator=g)
    f = torch.randn(n, 64, generator=g)
    idx = torch.randint(0, 700, (n,), generator=g)
    sk = torch.sort(keys)[0]
    q = torch.randint(0, 1 << 40, (n * 27,), generator=g)
    qkv = torch.randn(1, 8, 1024, 32, generator=g)
    tests = {
        'int64_shift_or': lambda d: ((grid.to(d) << 3) | (grid.to(d) >> 1)) & 255,
        'sort_int64_stable': lambda d: torch.sort(keys.to(d), stable=True)[1],
        'sort_int64_dim1_stable': lambda d: torch.sort(keys.to(d).reshape(4, -1), dim=1, stable=True)[1],
        'searchsorted_int64': lambda d: torch.searchsorted(sk.to(d), q.to(d)),
        'cumsum_int64': lambda d: torch.cumsum((keys.to(d) % 2), 0),
        'nonzero': lambda d: torch.nonzero(keys.to(d) % 3 == 0),
        # MPS scatter_는 int64 값 2^31 이상을 32비트로 자름(14:20 확인). garf_ts는 작은 값(행·칸 번호)만 scatter_한다
        'scatter_int64_big': lambda d: torch.zeros(n, dtype=torch.int64, device=d).scatter_(0, torch.randperm(n, generator=torch.Generator().manual_seed(1)).to(d), keys.to(d)),
        'scatter_int64_small': lambda d: torch.zeros(n, dtype=torch.int64, device=d).scatter_(0, torch.randperm(n, generator=torch.Generator().manual_seed(1)).to(d), torch.arange(n, device=d)),
        'gather_int64_big': lambda d: keys.to(d)[torch.randperm(n, generator=torch.Generator().manual_seed(1)).to(d)],
        'gather_int64_big_2d': lambda d: keys.to(d).reshape(4, -1)[:, torch.arange(0, n // 4, 3).to(d)],
        'index_put_2d': lambda d: _index_put(d, n),
        'scatter_reduce_amax': lambda d: torch.zeros(700, 64, device=d).scatter_reduce(
            0, idx.to(d).unsqueeze(1).expand(-1, 64), f.to(d), 'amax', include_self=False),
        'gather_rows': lambda d: f.to(d)[idx.to(d)],
        'sdpa_fp32': lambda d: torch.nn.functional.scaled_dot_product_attention(qkv.to(d), qkv.to(d) * 0.5, qkv.to(d)),
        'layer_norm': lambda d: torch.nn.functional.layer_norm(f.to(d), [64]),
        'gelu': lambda d: torch.nn.functional.gelu(f.to(d)),
        'vector_norm': lambda d: torch.linalg.vector_norm(f.to(d), 2.0, [-1], True),
        'float64_tensor': lambda d: f.to(d).double(),
        'randn_on_device': lambda d: torch.randn(2, 7, device=d),
    }
    out = {}
    for k, fn in tests.items():
        try:
            ref = fn('cpu')
            torch.mps.synchronize()
            r = fn('mps')
            torch.mps.synchronize()
            out[k] = {'ok': True, **({} if k == 'randn_on_device' else cmp(r, ref))}
        except Exception as e:  # noqa: BLE001
            out[k] = {'ok': False, 'error': err_text(e)}
        print(k, out[k], flush=True)
    return out


def _index_put(d, n):
    m = torch.full((700, 16), n, dtype=torch.int64, device=d)
    gid = (torch.arange(n, device=d) % 700)
    rank = (torch.arange(n, device=d) // 700)
    m[gid, rank] = torch.arange(n, device=d)
    return m


def stage(name, rec, fn):
    t0 = time.time()
    try:
        r = fn()
        torch.mps.synchronize()
        rec[name] = {'ok': True, 'sec': time.time() - t0}
        return r
    except Exception as e:  # noqa: BLE001
        rec[name] = {'ok': False, 'error': err_text(e), 'where': traceback.format_exc().strip().splitlines()[-3][:300]}
        return None
    finally:
        print(name, rec[name], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--sample', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--K', type=int, default=2)
    a = ap.parse_args()
    assert torch.backends.mps.is_available(), 'MPS 사용 불가'
    rep = {'torch': torch.__version__, 'fallback_env': os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '(unset)'),
           'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    rep['ops'] = op_tests()

    ld = lambda k, s: torch.as_tensor(np.fromfile(os.path.join(a.sample, k + '.f32'), np.float32).reshape(s))
    lp, ln = ld('lower_points', (-1, 3)), ld('lower_normals', (-1, 3))
    up, un = ld('upper_points', (-1, 3)), ld('upper_normals', (-1, 3))
    init = ld('initial', (a.K, 2, 7))
    n_l = lp.shape[0]
    model, _ = load_ckpt(a.ckpt, half_attention=True)
    cpu = model.eval()
    with torch.inference_mode():
        xyz_c, nrm_c, scale_c, cen_c = cpu.normalize(lp, ln, up, un)
        lat_c = cpu.encode(xyz_c, nrm_c, n_l, None)
        x_c, _, _ = cpu.sample(lat_c, xyz_c, nrm_c, scale_c, n_l, init, 20, True, False)
        T_c = cpu.to_matrix(x_c[:, 1], cen_c)
    mps = load_ckpt(a.ckpt, half_attention=True)[0].eval().to('mps')
    st = {}
    m = lambda t: t.to('mps')
    with torch.inference_mode():
        r = stage('normalize_mps_original', st, lambda: mps.normalize(m(lp), m(ln), m(up), m(un)))
        if r is None:   # 원본 normalize는 float64 → FP32로 같은 식을 MPS에서 계산
            def norm32():
                lo, upp = m(lp) / 50.0, m(up) / 50.0
                c_l, c_u = lo.mean(0), upp.mean(0)
                pl, pu = lo - c_l, upp - c_u
                sl, su = pl.abs().max(), pu.abs().max()
                return (torch.cat([pl / sl, pu / su], 0), torch.cat([m(ln), m(un)], 0),
                        torch.stack([sl, su]).reshape(2, 1), torch.stack([c_l, c_u]) * 50.0)
            r = stage('normalize_mps_fp32', st, norm32)
        xyz_m, nrm_m, scale_m, cen_m = r
        st['normalize_vs_cpu'] = {'xyz': cmp(xyz_m, xyz_c), 'scale': cmp(scale_m, scale_c),
                                  'centers_mm': cmp(cen_m.cpu().double(), cen_c)}
        # 인코더는 CPU 정규화 결과를 넣어 비교 (정규화 차이와 분리)
        lat_m = stage('encode_mps', st, lambda: mps.encode(m(xyz_c), m(nrm_c), n_l, None))
        if lat_m is not None:
            st['encode_vs_cpu'] = cmp(lat_m, lat_c)
        xm = stage('sample_mps', st, lambda: mps.sample(m(lat_c), m(xyz_c), m(nrm_c), m(scale_c), n_l, m(init), 20, True, False)[0])
        if xm is not None:
            st['sample_vs_cpu'] = cmp(xm, x_c)
        r = stage('to_matrix_mps_original', st, lambda: mps.to_matrix(m(x_c[:, 1]), m(cen_c.float())))
    rep['stages'] = st
    rep['T_cpu0'] = T_c[0].tolist()
    rep['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rep, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('보고서', a.out)


if __name__ == '__main__':
    main()
