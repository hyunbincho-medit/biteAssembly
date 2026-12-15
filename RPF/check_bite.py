"""RPF 래퍼 검증 (학습 전에 한 번). GPU·학습 가중치 없이 돌아갑니다.

  python RPF/check_bite.py

1. 데이터셋: 부품마다 '입력 점 @ R.T + t = 조립 점'이 맞는지, 조립 상태가 실제 교합(상악·하악이 맞닿음)인지.
2. 입력 변환과 되돌림: 정답 조립 점군을 예측 대신 넣으면 bitedata 정답 변환이 그대로 나오는지 (오차 0).
"""
import os

from rpf_common import H5_PATH, assembled_to_T, make_dataset_class, pairs_to_batch

import numpy as np
import torch
from scipy.spatial import cKDTree
from bitedata import POINTS_DIR, SCALE_MM
from bitedata.metrics import point_rmse_mm, rot_err_deg
from bitedata.poses import pose_rng, sample_pair, apply


def check_dataset(n=6):
    DS = make_dataset_class()
    for split in ('train', 'val'):
        ds = DS(split, H5_PATH, num_points_to_sample=5000,
                random_scale_range=(0.75, 1.25) if split == 'train' else None, limit_sets=3)
        for i in range(min(n, len(ds))):
            d = ds[i]
            k = int(d['points_per_part'][0])
            for p, (st, ed) in enumerate(((0, k), (k, 2 * k))):
                rec = d['pointclouds'][st:ed] @ d['rotations'][p].T + d['translations'][p]
                assert np.allclose(rec, d['pointclouds_gt'][st:ed], atol=1e-5), (split, i, p)
            lo, up = d['pointclouds_gt'][:k], d['pointclouds_gt'][k:]
            dist_mm = cKDTree(lo).query(up)[0] * d['scales'] * SCALE_MM
            assert d['anchor_indices'][:k].all() and not d['anchor_indices'][k:].any()
            assert len(np.unique(d['pointclouds'][:k], axis=0)) == k, '점 중복'
            print(f'  {split} {d["name"]}: 재구성 OK, 상악→하악 최근접 거리 p5 {np.percentile(dist_mm, 5):.2f}mm, '
                  f'scale {float(d["scales"]):.3f}')
    print('1. 데이터셋 OK')


def check_roundtrip(n=8):
    names = sorted(f[:-4] for f in os.listdir(POINTS_DIR) if f.endswith('.npz'))[:n]
    pairs = [sample_pair(np.load(os.path.join(POINTS_DIR, s + '.npz')), pose_rng(s, 0), 2500) for s in names]
    batch, info = pairs_to_batch(pairs, device='cpu')
    # 정답 조립: 하악은 입력 그대로(정규화), 상악은 정답 변환으로 하악 입력 좌표에 놓은 뒤 같은 정규화
    asm = batch['pointclouds'].clone()
    for b, p in enumerate(pairs):
        up_in_ref = apply(p['transform'].astype(np.float64), p['src_points'])
        asm[b, 2500:] = torch.from_numpy((up_in_ref - info['c_l'][b]) / info['scale'][b]).float()
    Ts = assembled_to_T(batch, info, asm)
    for p, T in zip(pairs, Ts):
        T_gt = p['transform'].astype(np.float64)
        r, e = rot_err_deg(T[:3, :3], T_gt[:3, :3]), point_rmse_mm(p['src_points'], T, T_gt)
        assert r < 0.05 and e < 0.01, (r, e)
    print(f'2. 입력 변환·되돌림 OK ({n}쌍, 정답을 넣으면 회전·RMSE 오차 ≈ 0)')


if __name__ == '__main__':
    check_dataset()
    check_roundtrip()
