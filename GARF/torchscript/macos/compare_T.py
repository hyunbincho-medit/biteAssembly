"""T-019: 4x4 결과 파일(K*4 줄 × 4) 여러 개를 기준 파일과 비교.

  python GARF/torchscript/macos/compare_T.py <기준.txt> <비교1.txt> [비교2.txt ...]
회전 차이는 atan2(|skew|, (tr-1)/2), 이동은 벡터 노름(mm). 직교 오차와 |det-1|도 함께 출력한다.
"""
import os
import sys

import numpy as np


def load(p):
    return np.loadtxt(p).reshape(-1, 4, 4)


def rot_deg(Ra, Rb):
    M = Ra @ Rb.T
    s = 0.5 * np.linalg.norm([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    return float(np.degrees(np.arctan2(s, (np.trace(M) - 1) / 2)))


def main():
    ref = load(sys.argv[1])
    print(f'기준 {sys.argv[1]}')
    for p in sys.argv[2:]:
        T = load(p)
        R = T[:, :3, :3]
        rd = max(rot_deg(a[:3, :3], b[:3, :3]) for a, b in zip(T, ref))
        tm = max(float(np.linalg.norm(a[:3, 3] - b[:3, 3])) for a, b in zip(T, ref))
        orth = float(np.abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max())
        det = float(np.abs(np.linalg.det(R) - 1).max())
        print(f'{os.path.basename(p):28s} 회전 {rd:.3e}°  이동 {tm:.3e} mm  max|ΔT| {np.abs(T - ref).max():.3e}  '
              f'직교 {orth:.1e}  |det-1| {det:.1e}  유한 {np.isfinite(T).all()}')


if __name__ == '__main__':
    main()
