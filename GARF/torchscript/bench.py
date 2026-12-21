"""garf_ts.pt 지연시간·최대 메모리 측정 (T-018 E007). torch와 numpy만 씁니다(Windows·Linux 공용).

  python GARF/torchscript/bench.py <garf_ts.pt> <sample_dir> [--device cuda|cpu] [--K 1,5] [--tf32 0,1] [--repeat 5] [--out x.json]
- 예열 2회 뒤 repeat회 측정(중앙값·최소). TensorExpr 융합은 끔(C++ 예제와 같음).
- 단계별 시간: 인코더(encode) / 생성 루프(sample) / 전체(forward).
- CUDA 최대 메모리: torch.cuda.max_memory_allocated (PyTorch 할당 기준, 시스템 전체 사용량과 다름).
- TF32: 같은 시작 자세에서 TF32 끔 결과와의 회전·이동 차이도 기록.
"""
import argparse
import json
import platform
import statistics
import sys
import time

import numpy as np
import torch


def rot_deg(Ra, Rb):
    M = Ra @ Rb.T
    s = 0.5 * np.linalg.norm([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    return float(np.degrees(np.arctan2(s, (np.trace(M) - 1) / 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pt')
    ap.add_argument('sample_dir')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--K', default='1,5')
    ap.add_argument('--tf32', default='0,1')
    ap.add_argument('--repeat', type=int, default=5)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    torch._C._jit_set_texpr_fuser_enabled(False)
    dev = torch.device(a.device)
    cuda = dev.type == 'cuda'
    t0 = time.perf_counter()
    m = torch.jit.load(a.pt, map_location=dev)
    load_s = time.perf_counter() - t0
    rd = lambda n: torch.from_numpy(np.fromfile(f'{a.sample_dir}/{n}.f32', np.float32).reshape(-1, 3)).to(dev)
    lp, ln, up, un = rd('lower_points'), rd('lower_normals'), rd('upper_points'), rd('upper_normals')
    n_l = lp.shape[0]
    sync = (lambda: torch.cuda.synchronize()) if cuda else (lambda: None)
    res = {'pt': a.pt, 'device': torch.cuda.get_device_name(0) if cuda else platform.processor() or 'cpu',
           'threads': torch.get_num_threads(), 'torch': torch.__version__, 'platform': sys.platform,
           'load_s': load_s, 'runs': []}
    ref = {}
    for K in [int(k) for k in a.K.split(',')]:
        torch.manual_seed(0)
        init = m.initial_poses(K, dev).clone()
        for tf in [int(t) for t in a.tf32.split(',')]:
            if not cuda and tf:
                continue
            torch.backends.cuda.matmul.allow_tf32 = bool(tf)
            torch.backends.cudnn.allow_tf32 = bool(tf)
            times, t_enc, t_smp = [], [], []
            with torch.inference_mode():
                for i in range(2 + a.repeat):
                    if cuda:
                        torch.cuda.reset_peak_memory_stats()
                    sync()
                    s0 = time.perf_counter()
                    T = m(lp, ln, up, un, K, 20, init, True)
                    sync()
                    s1 = time.perf_counter()
                    if i >= 2:
                        times.append(s1 - s0)
                        xyz, nrm, scale, cen = m.normalize(lp, ln, up, un)
                        sync()
                        e0 = time.perf_counter()
                        lat = m.encode(xyz, nrm, n_l, None)
                        sync()
                        e1 = time.perf_counter()
                        m.sample(lat, xyz, nrm, scale, n_l, init, 20, True, False)
                        sync()
                        e2 = time.perf_counter()
                        t_enc.append(e1 - e0)
                        t_smp.append(e2 - e1)
            T = T.cpu().numpy()
            if tf == 0:
                ref[K] = T
            d = ref.get(K)
            r = {'K': K, 'tf32': tf, 'median_s': statistics.median(times), 'min_s': min(times),
                 'encode_median_s': statistics.median(t_enc), 'sample_median_s': statistics.median(t_smp),
                 'peak_mem_mb': torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None}
            if d is not None and tf:
                r['vs_tf32_off_rot_deg'] = max(rot_deg(x[:3, :3], y[:3, :3]) for x, y in zip(T, d))
                r['vs_tf32_off_trans_mm'] = float(np.abs(T[:, :3, 3] - d[:, :3, 3]).max())
            res['runs'].append(r)
            print(json.dumps(r), flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
