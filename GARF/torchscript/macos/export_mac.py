"""T-019 E004: macOS용 `.pt` 내보내기와 경로별 비교.

- `GarfBiteMac`(garf_mac.py)을 torch.jit.script로 저장한다. 연산 목록과 비 aten/prim 연산을 기록한다.
- 같은 입력·시작 자세(sample/initial.f32)로 다음을 비교한다.
  cpu_base   : T-018 코드 그대로 내보낸 `.pt`(--base_pt) CPU 실행. 기준
  cpu_mac    : macOS `.pt` CPU 실행. 기준과 비트 단위로 같아야 한다(회귀 검사)
  mps_pure   : macOS `.pt` MPS 실행(정규화·행렬 복원까지 MPS float32, 마지막에 CPU float64로 옮김)
  mps_mixed  : 정규화·행렬 복원은 CPU float64, 인코더·생성은 MPS(T-018 `.pt`의 export 메서드 사용)
- 자동 CPU fallback을 끄고 실행해야 한다(PYTORCH_ENABLE_MPS_FALLBACK=0).

  PYTORCH_ENABLE_MPS_FALLBACK=0 python GARF/torchscript/macos/export_mac.py \
      --ckpt GARF/runs/saved_model/t015_e006/best_raw.ckpt \
      --base_pt GARF/runs/torchscript/macos/t015_e006/garf_ts.pt \
      --sample GARF/runs/torchscript/macos/t015_e006/sample \
      --out GARF/runs/torchscript/macos/t015_e006/garf_ts_mac.pt
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from garf_mac import load_mac  # noqa: E402
from weights import sha256  # noqa: E402


def rot_deg(Ra, Rb):
    M = Ra @ Rb.T
    s = 0.5 * np.linalg.norm([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    return float(np.degrees(np.arctan2(s, (np.trace(M) - 1) / 2)))


def tdiff(a, b):
    return {'rot_deg': max(rot_deg(x[:3, :3], y[:3, :3]) for x, y in zip(a, b)),
            'trans_mm': float(np.abs(a[:, :3, 3] - b[:, :3, 3]).max()), 'max_abs': float(np.abs(a - b).max())}


def props(T):
    R = T[:, :3, :3]
    return {'finite': bool(np.isfinite(T).all()), 'orth_err': float(np.abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max()),
            'det_dev': float(np.abs(np.linalg.det(R) - 1).max()), 'last_row_ok': bool(np.all(T[:, 3] == [0, 0, 0, 1]))}


def sync(dev):
    if dev == 'mps':
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--base_pt', required=True)
    ap.add_argument('--sample', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--repeat', type=int, default=3)
    a = ap.parse_args()
    torch._C._jit_set_texpr_fuser_enabled(False)
    out_dir = os.path.dirname(os.path.abspath(a.out))
    rep = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'torch': torch.__version__, 'ckpt_sha256': sha256(a.ckpt),
           'mps_fallback_env': os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '(unset)')}
    model, lrep = load_mac(a.ckpt)
    rep['load'] = {k: lrep[k] for k in ('n_loaded', 'n_unused', 'n_values_loaded', 'perms')}
    scripted = torch.jit.script(model)
    scripted.save(a.out)
    ops = sorted(set(torch.jit.export_opnames(scripted)))
    open(os.path.join(out_dir, 'opnames_mac.txt'), 'w').write('\n'.join(ops) + '\n')
    base_ops = open(os.path.join(os.path.dirname(os.path.abspath(a.base_pt)), 'opnames.txt')).read().split()
    rep['pt'] = {'path': a.out, 'bytes': os.path.getsize(a.out), 'sha256': sha256(a.out), 'n_ops': len(ops),
                 'non_aten_prim': [o for o in ops if o.split('::')[0] not in ('aten', 'prim')],
                 'ops_added_vs_base': sorted(set(ops) - set(base_ops)), 'ops_removed_vs_base': sorted(set(base_ops) - set(ops))}
    print('저장', json.dumps(rep['pt'], ensure_ascii=False), flush=True)

    ld = lambda k, s: torch.as_tensor(np.fromfile(os.path.join(a.sample, k + '.f32'), np.float32).reshape(s))
    lp, ln, up, un = ld('lower_points', (-1, 3)), ld('lower_normals', (-1, 3)), ld('upper_points', (-1, 3)), ld('upper_normals', (-1, 3))
    init = ld('initial', (-1, 2, 7))
    K, n_l = init.shape[0], lp.shape[0]
    runs, times = {}, {}

    def timed(name, dev, fn):
        Ts, ts = [], []
        for _ in range(a.repeat):
            sync(dev)
            t0 = time.perf_counter()
            with torch.inference_mode():
                T = fn()
            sync(dev)
            ts.append(time.perf_counter() - t0)
            Ts.append(T.cpu().numpy())
        runs[name] = Ts[-1]
        times[name] = ts
        rep.setdefault('repeat_identical', {})[name] = all(np.array_equal(Ts[0], t) for t in Ts[1:])
        print(name, 'sec', [round(t, 2) for t in ts], 'dtype', T.dtype, 'device', T.device,
              '반복 동일', rep['repeat_identical'][name], flush=True)

    base = torch.jit.load(a.base_pt, map_location='cpu')
    timed('cpu_base', 'cpu', lambda: base(lp, ln, up, un, K, 20, init, True))
    mac_cpu = torch.jit.load(a.out, map_location='cpu')
    timed('cpu_mac', 'cpu', lambda: mac_cpu(lp, ln, up, un, K, 20, init, True))
    mac_mps = torch.jit.load(a.out, map_location='mps')
    m = lambda t: t.to('mps')
    timed('mps_pure', 'mps', lambda: mac_mps(m(lp), m(ln), m(up), m(un), K, 20, m(init), True))
    base_mps = torch.jit.load(a.base_pt, map_location='mps')

    def mixed():
        xyz, nrm, scale, cen = base.normalize(lp, ln, up, un)          # CPU float64
        lat = base_mps.encode(m(xyz), m(nrm), n_l, None)
        x, _, _ = base_mps.sample(lat, m(xyz), m(nrm), m(scale), n_l, m(init), 20, True, False)
        return base.to_matrix(x[:, 1].cpu(), cen)                    # CPU float64
    timed('mps_mixed', 'mps', mixed)
    # 시작 자세 없이 내부 난수(장치별 생성기) 경로도 돌기만 하는지 확인
    with torch.inference_mode():
        torch.manual_seed(0)
        Tn = mac_mps(m(lp), m(ln), m(up), m(un), K, 20, None, True)
    rep['mps_internal_noise'] = {'ok': True, 'dtype': str(Tn.dtype), 'device': str(Tn.device), **props(Tn.numpy())}

    rep['diff'] = {'cpu_mac_vs_cpu_base': tdiff(runs['cpu_mac'], runs['cpu_base']),
                   'mps_pure_vs_cpu_base': tdiff(runs['mps_pure'], runs['cpu_base']),
                   'mps_mixed_vs_cpu_base': tdiff(runs['mps_mixed'], runs['cpu_base']),
                   'mps_pure_vs_mps_mixed': tdiff(runs['mps_pure'], runs['mps_mixed'])}
    rep['props'] = {k: props(v) for k, v in runs.items()}
    rep['sec'] = times
    for k, v in rep['diff'].items():
        print(k, v, flush=True)
    for k, v in rep['props'].items():
        print(k, v, flush=True)
    np.savetxt(os.path.join(a.sample, 'expected_T_mm_mps.txt'), runs['mps_pure'].reshape(-1, 4), fmt='%.17g')
    rep['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    json.dump(rep, open(os.path.join(out_dir, 'e004_report.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('보고서', os.path.join(out_dir, 'e004_report.json'))


if __name__ == '__main__':
    main()
