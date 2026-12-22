"""T-019 E008 조사: MPS 추론 속도 개선 후보의 시간과 정확도 (Python eager, 연구용 시험).

`.pt`의 가중치를 eager `GarfBiteMac`에 넣고, 같은 시작 자세로 후보마다 다음을 잰다.
  1. 샘플 1세트(K=1) 전체 추론 시간 (첫 호출 제외 중앙값)
  2. val 앞 N세트 × full/cut: 기준(fp32, 20단계)과의 회전·이동 차이, RMSE, 뒤집힘·5 mm 초과·NaN

후보 (배포 `.pt`는 바꾸지 않는다):
  fp32       기준. TorchScript MPS 경로와 같은 계산
  attn16     Denoiser attention의 q·k·v만 fp16 (T-018 CUDA 배포본과 같은 정밀도 정책)
  amp16      Denoiser 호출만 torch.autocast(mps, fp16) (원본 학습·평가의 fp16 autocast와 같은 정책, 자세 적분은 fp32)
  steps10    fp32, 본 단계 20 → 10
  amp16_s10  amp16 + 10단계
  explicit   attention을 softmax(QKᵀ/√d)V 직접 계산 (torch 2.9.0 MPS SDPA 저하 회피 후보)
  explicit16 explicit + q·k·v fp16
  sdpa_chunk SDPA를 query 1,250개 단위로 나눠 계산 (attention 행렬 메모리 감소 후보)
  expl_chunk explicit을 query 1,250개 단위로
attention 대체는 garf_ts의 F.scaled_dot_product_attention 호출(인코더·Denoiser 모두)에 적용한다.

  python GARF/torchscript/macos/speed_variants.py --pt <garf_ts_mac.pt> --sample <sample_k1> --limit 16 --out_dir <dir>
test는 쓰지 않는다.
"""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import garf_ts  # noqa: E402
from garf_mac import GarfBiteMac  # noqa: E402
from eval_mac import cpu_initial  # noqa: E402
from eval_val import STD_POINTS, make_pairs, summarize  # noqa: E402
from bitedata import SCALE_MM, SPLIT_CSV  # noqa: E402
from bitedata.metrics import evaluate_pair  # noqa: E402
from bitedata.poses import stored_in_pose  # noqa: E402

DEV = torch.device('mps')
VARIANTS = {'fp32': dict(attn16=False, amp=False, steps=20), 'attn16': dict(attn16=True, amp=False, steps=20),
            'amp16': dict(attn16=False, amp=True, steps=20), 'steps10': dict(attn16=False, amp=False, steps=10),
            'amp16_s10': dict(attn16=False, amp=True, steps=10),
            'explicit': dict(attn16=False, amp=False, steps=20, attn='explicit'),
            'explicit16': dict(attn16=True, amp=False, steps=20, attn='explicit'),
            'sdpa_chunk': dict(attn16=False, amp=False, steps=20, attn='sdpa_chunk'),
            'expl_chunk': dict(attn16=False, amp=False, steps=20, attn='expl_chunk')}
CHUNK = 1250
_orig_qkv = garf_ts.EncoderLayer._qkv
_orig_dn = garf_ts.Denoiser.forward
STATE = {'attn16': False, 'amp': False, 'attn': 'sdpa'}
_F = garf_ts.F


def _explicit(q, k, v):
    return torch.softmax((q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5), -1) @ v


def _attention(q, k, v):
    mode = STATE['attn']
    if mode == 'sdpa':
        return _F.scaled_dot_product_attention(q, k, v)
    fn = _explicit if mode.startswith('expl') else _F.scaled_dot_product_attention
    if not mode.endswith('chunk') or q.shape[-2] <= CHUNK:
        return fn(q, k, v)
    return torch.cat([fn(q[..., i:i + CHUNK, :], k, v) for i in range(0, q.shape[-2], CHUNK)], -2)


class _FProxy:
    """garf_ts의 F 대신: scaled_dot_product_attention만 바꾸고 나머지는 torch.nn.functional 그대로."""
    scaled_dot_product_attention = staticmethod(_attention)

    def __getattr__(self, name):
        return getattr(_F, name)


garf_ts.F = _FProxy()


def _qkv(self, x):
    q, k, v = _orig_qkv(self, x)
    if STATE['attn16']:
        q, k, v = q.half(), k.half(), v.half()
    return q, k, v


def _dn_forward(self, *args):
    """amp: Denoiser 호출만 fp16 autocast (자세 적분·행렬 복원은 fp32 유지), 출력은 fp32로 되돌린다."""
    if STATE['amp']:
        with torch.autocast('mps', dtype=torch.float16):
            return _orig_dn(self, *args).float()
    return _orig_dn(self, *args)


garf_ts.EncoderLayer._qkv = _qkv
garf_ts.Denoiser.forward = _dn_forward


def infer(model, lp, ln, up, un, init, cfg):
    STATE['attn16'], STATE['amp'], STATE['attn'] = cfg['attn16'], cfg['amp'], cfg.get('attn', 'sdpa')
    with torch.inference_mode():
        xyz, nrm, scale, cen = model.normalize(lp, ln, up, un)
        lat = model.encode(xyz, nrm, lp.shape[0], None)
        x, _, _ = model.sample(lat, xyz, nrm, scale, lp.shape[0], init, cfg['steps'], True, False)
        return model.to_matrix(x[:, 1], cen)


def rot_deg(Ra, Rb):
    """두 회전의 각도 차이. arccos(trace) 대신 2·asin(‖Ra−Rb‖_F/√8)로 작은 각도에서도 수치 오차가 작다."""
    d = np.linalg.norm(np.asarray(Ra, np.float64) - np.asarray(Rb, np.float64)) / np.sqrt(8.0)
    return float(np.degrees(2 * np.arcsin(min(d, 1.0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pt', required=True)
    ap.add_argument('--sample', required=True)
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--limit', type=int, default=16)
    ap.add_argument('--repeat', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out_dir', required=True)
    a = ap.parse_args()
    assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '1'
    os.makedirs(a.out_dir, exist_ok=True)
    model = GarfBiteMac(half_attention=True)
    model.load_state_dict(torch.jit.load(a.pt, map_location='cpu').state_dict(), strict=True)
    model = model.eval().to(DEV)
    names = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig').query("split == 'val'")['set'].tolist()[:a.limit]
    rd = lambda n, c: torch.from_numpy(np.fromfile(f'{a.sample}/{n}.f32', np.float32).reshape(-1, c)).to(DEV)
    s_in = [rd('lower_points', 3), rd('lower_normals', 3), rd('upper_points', 3), rd('upper_normals', 3),
            rd('initial', 7).reshape(-1, 2, 7)]
    vs = a.variants.split(',')
    assert vs[0] == 'fp32', '첫 후보는 기준 fp32'
    res = {'torch': torch.__version__, 'limit': a.limit, 'seed': a.seed, 'variants': {}}
    T_ref = {}
    for v in vs:
        cfg = VARIANTS[v]
        ts = []
        for _ in range(a.repeat + 1):
            torch.mps.synchronize()
            t0 = time.perf_counter()
            infer(model, *s_in, cfg)
            torch.mps.synchronize()
            ts.append(time.perf_counter() - t0)
        r = {'cfg': cfg, 'sample_first_s': ts[0], 'sample_median_s': statistics.median(ts[1:]),
             'driver_MB': torch.mps.driver_allocated_memory() / 2**20}
        rows = []
        for variant in ('full', 'cut'):
            for z, pair in make_pairs(names, STD_POINTS, variant):
                f = lambda k, s=1.0: torch.as_tensor(pair[k].astype(np.float32) * np.float32(s)).to(DEV)
                lp, ln, up, un = f('ref_points', SCALE_MM), f('ref_normals'), f('src_points', SCALE_MM), f('src_normals')
                torch.mps.synchronize()
                t0 = time.perf_counter()
                Tm = infer(model, lp, ln, up, un, cpu_initial(a.seed).to(DEV), cfg)[0].numpy()
                sec = time.perf_counter() - t0
                key = (pair['set'], variant)
                if v == 'fp32':
                    T_ref[key] = Tm
                T = Tm.copy()
                T[:3, 3] /= SCALE_MM
                row = {'set': pair['set'], 'variant': variant, 'sec': sec,
                       'd_rot_deg': rot_deg(T_ref[key][:3, :3], Tm[:3, :3]),
                       'd_trans_mm': float(np.linalg.norm(T_ref[key][:3, 3] - Tm[:3, 3]))}
                if np.isfinite(T).all():
                    row.update(evaluate_pair(stored_in_pose(z, pair, SCALE_MM), T, SCALE_MM))
                else:
                    row['rmse_mm'] = np.nan
                rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(a.out_dir, f'{v}.csv'), index=False, encoding='utf-8-sig')
        for variant in ('full', 'cut'):
            d = df[df.variant == variant]
            s = summarize(d)
            s.update({'d_rot_median': float(d.d_rot_deg.median()), 'd_rot_max': float(d.d_rot_deg.max()),
                      'd_trans_median': float(d.d_trans_mm.median()), 'd_trans_max': float(d.d_trans_mm.max())})
            r[variant] = s
        res['variants'][v] = r
        print(f"{v}: 샘플 {r['sample_median_s']:.2f}s (첫 {r['sample_first_s']:.2f}s) 드라이버 {r['driver_MB']:.0f}MB | "
              + ' | '.join(f"{k} RMSE중앙 {r[k]['rmse_median']:.3f} >5mm {r[k]['n_gt5']} 뒤집힘 {r[k]['n_flip_gt90']} "
                           f"NaN {r[k]['n_nan']} Δ회전 중앙/최대 {r[k]['d_rot_median']:.3f}/{r[k]['d_rot_max']:.2f}° "
                           f"Δ이동 최대 {r[k]['d_trans_max']:.2f}mm" for k in ('full', 'cut')), flush=True)
        json.dump(res, open(os.path.join(a.out_dir, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
