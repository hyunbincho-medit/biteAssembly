"""T-019 E008 보조: macOS `.pt` 단계별 시간(정규화·인코더·생성·행렬 복원)과 MPS 메모리 (Python TorchScript).

  python GARF/torchscript/macos/bench_stages.py <garf_ts_mac.pt> <sample_dir> <cpu|mps> [repeat=10] [out.json]
sample_dir/initial.f32의 K를 쓴다. 첫 호출(예열)은 따로 기록하고 이후 호출의 중앙값을 낸다. 장치마다 동기화 후 잰다.
"""
import json
import statistics
import sys
import time

import numpy as np
import torch


def main():
    pt, d, dev = sys.argv[1:4]
    repeat = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    out = sys.argv[5] if len(sys.argv) > 5 else ''
    torch._C._jit_set_texpr_fuser_enabled(False)
    sync = torch.mps.synchronize if dev == 'mps' else (lambda: None)
    m = torch.jit.load(pt, map_location=dev)
    rd = lambda n, c: torch.from_numpy(np.fromfile(f'{d}/{n}.f32', np.float32).reshape(-1, c)).to(dev)
    lp, ln, up, un = rd('lower_points', 3), rd('lower_normals', 3), rd('upper_points', 3), rd('upper_normals', 3)
    init = rd('initial', 7).reshape(-1, 2, 7)
    K, n_l = init.shape[0], lp.shape[0]
    rec = {k: [] for k in ('normalize', 'encode', 'sample', 'to_matrix', 'total')}
    with torch.inference_mode():
        for _ in range(repeat + 1):
            t = [time.perf_counter()]
            xyz, nrm, scale, cen = m.normalize(lp, ln, up, un)
            sync(); t.append(time.perf_counter())
            lat = m.encode(xyz, nrm, n_l, None)
            sync(); t.append(time.perf_counter())
            x, _, _ = m.sample(lat, xyz, nrm, scale, n_l, init, 20, True, False)
            sync(); t.append(time.perf_counter())
            T = m.to_matrix(x[:, 1], cen).cpu()
            sync(); t.append(time.perf_counter())
            for k, a, b in zip(('normalize', 'encode', 'sample', 'to_matrix'), t[:-1], t[1:]):
                rec[k].append(b - a)
            rec['total'].append(t[-1] - t[0])
    res = {'device': dev, 'K': K, 'repeat': repeat, 'torch': torch.__version__,
           'first': {k: v[0] for k, v in rec.items()},
           'median_after_first': {k: statistics.median(v[1:]) for k, v in rec.items()},
           'finite': bool(torch.isfinite(T).all())}
    if dev == 'mps':
        res['mps_current_allocated_MB'] = torch.mps.current_allocated_memory() / 2**20
        res['mps_driver_allocated_MB'] = torch.mps.driver_allocated_memory() / 2**20
    print(json.dumps(res, ensure_ascii=False))
    if out:
        json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
