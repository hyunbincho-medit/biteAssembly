"""T-014: 큰 회전 실패의 회전축을 턱 기준 축으로 나타냅니다 (진단 전용, 정답 사용).

세계(GT mm) 좌표의 오차 회전 E = R_ref^T R_pred R_src (상악을 정답 위치에서 예측 위치로 옮기는 회전)의 축을
 u  = 하악→상악 중심 방향(교합 방향), a1 = 하악 점 주성분 1(좌우), a2 = u와 a1에 수직(앞뒤)
에 대해 |cos|로 나타냅니다.
사용: python MOCA/diag_flip_axis.py CSV경로 [--min_deg 90]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bitedata import POINTS_DIR, SCALE_MM  # noqa: E402
from bitedata.poses import pose_rng, sample_pair  # noqa: E402


def axis_angle(R):
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    if ang > 179:      # 180° 근처: 대칭 부분에서 축을 구함
        B = (R + np.eye(3)) / 2
        ax = B[:, np.argmax(np.diag(B))]
    else:
        ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return ang, ax / np.linalg.norm(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--min_deg', type=float, default=90)
    ap.add_argument('--pose_seed', type=int, default=0)
    a = ap.parse_args()
    d = pd.read_csv(a.csv, encoding='utf-8-sig')
    d = d[d['rot_err_deg'] > a.min_deg]
    rows = []
    for _, r in d.iterrows():
        z = np.load(os.path.join(POINTS_DIR, r['set'] + '.npz'))
        pair = sample_pair(z, pose_rng(r['set'], a.pose_seed), 2500, cut_prob=1.0 if r['variant'] == 'cut' else 0.0,
                           scale=SCALE_MM)
        T = np.array([r[f'p{k:02d}'] for k in range(16)]).reshape(4, 4)
        Rr, Rs = pair['N_ref'][:3, :3] * SCALE_MM, pair['N_src'][:3, :3] * SCALE_MM
        E = Rr.T @ T[:3, :3] @ Rs
        ang, ax = axis_angle(E)
        lo, up = z[f"lower_{r['variant']}_p"], z[f"upper_{r['variant']}_p"]
        u = up.mean(0) - lo.mean(0)
        u /= np.linalg.norm(u)
        X = lo - lo.mean(0)
        X = X - np.outer(X @ u, u)
        a1 = np.linalg.svd(X, full_matrices=False)[2][0]
        a2 = np.cross(u, a1)
        rows.append({'set': r['set'], 'rot': ang, 'up': abs(ax @ u), 'lr': abs(ax @ a1), 'ap': abs(ax @ a2)})
    o = pd.DataFrame(rows)
    print(f'n={len(o)} (rot>{a.min_deg:g})')
    print(o[['rot', 'up', 'lr', 'ap']].describe().round(3))
    dom = o[['up', 'lr', 'ap']].idxmax(axis=1).value_counts(normalize=True).round(3)
    print('가장 가까운 축 비율:', dom.to_dict())


if __name__ == '__main__':
    main()
