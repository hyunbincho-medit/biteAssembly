"""garf_ts.pt를 Python TorchScript로 실행해 C++ 예제와 같은 형식으로 결과를 저장합니다 (T-018 E005, Windows·Linux 공용).

  python GARF/torchscript/run_pt.py <garf_ts.pt> <sample_dir> <cuda|cpu> <out.txt> [repeat=3] [initial=1] [K=2]
torch와 numpy만 씁니다. TensorExpr 융합은 C++ 예제 기본값과 같게 끕니다.
"""
import sys
import time

import numpy as np
import torch


def main():
    pt, d, dev, out = sys.argv[1:5]
    repeat = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    use_init = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    K = int(sys.argv[7]) if len(sys.argv) > 7 else 2
    torch._C._jit_set_texpr_fuser_enabled(False)
    m = torch.jit.load(pt, map_location=dev)
    rd = lambda n, c: torch.from_numpy(np.fromfile(f'{d}/{n}.f32', np.float32).reshape(-1, c)).to(dev)
    lp, ln, up, un = rd('lower_points', 3), rd('lower_normals', 3), rd('upper_points', 3), rd('upper_normals', 3)
    init = rd('initial', 7).reshape(-1, 2, 7) if use_init else None
    if init is not None:
        K = init.shape[0]
    times, T0 = [], None
    with torch.inference_mode():
        for _ in range(repeat):
            if init is None:
                torch.manual_seed(0)
            if dev == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            T = m(lp, ln, up, un, K, 20, init, True)
            if dev == 'cuda':
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            T = T.cpu().numpy()
            T0 = T if T0 is None else T0
            print(f'run {len(times) - 1}: {1000 * times[-1]:.1f} ms | max |T - T_run0| {np.abs(T - T0).max():.3e}', flush=True)
    np.savetxt(out, T.reshape(-1, 4), fmt='%.17g')
    print(f'torch {torch.__version__} {sys.platform} {dev} saved {out}')


if __name__ == '__main__':
    main()
