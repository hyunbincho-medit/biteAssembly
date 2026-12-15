"""턱마다 독립적인 입력 자세를 만들고 정답 변환을 계산합니다.

입력 변환(턱 j):  x_in = (R_j (x - c_j) + t_j) / s     x: GT 좌표(mm), c_j: 그 턱 점들의 중심
정답 변환:        T_gt = N_ref · N_src⁻¹  (src 입력 좌표 → ref 입력 좌표, 단위는 s로 나눈 값)
"""
import zlib

import numpy as np
from scipy.spatial.transform import Rotation

from . import SCALE_MM


def pose_rng(set_name, seed=0):
    """세트 이름과 seed로 정해지는 난수 생성기. 테스트 입력 자세를 모든 모델에서 같게 만들 때 씁니다."""
    return np.random.default_rng([int(seed), zlib.crc32(set_name.encode('utf-8'))])


def random_rotation(rng, mode='so3', max_deg=15.0):
    """mode: 'so3' 전 방향 균일 | 'small' 무작위 축으로 0~max_deg° | 'none' 회전 없음"""
    if mode == 'so3':
        return Rotation.random(random_state=rng).as_matrix()
    if mode == 'small':
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        return Rotation.from_rotvec(axis * np.deg2rad(rng.uniform(0.0, max_deg))).as_matrix()
    if mode == 'none':
        return np.eye(3)
    raise ValueError(mode)


def input_transform(points_mm, rng, rot_mode='so3', max_deg=15.0, trans_mm=10.0, scale=SCALE_MM):
    """GT 좌표(mm) → 입력 좌표로 가는 4x4 행렬 N과 회전 R."""
    c = np.asarray(points_mm, np.float64).mean(0)
    R = random_rotation(rng, rot_mode, max_deg)
    t = rng.uniform(-trans_mm, trans_mm, 3) if trans_mm > 0 else np.zeros(3)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t - R @ c
    N = np.diag([1.0 / scale] * 3 + [1.0]) @ M
    return N, R


def apply(T, p):
    return np.asarray(p, np.float64) @ T[:3, :3].T + T[:3, 3]


def make_pair(ref_p, ref_n, src_p, src_n, rng, rot_mode='so3', max_deg=15.0, trans_mm=10.0, scale=SCALE_MM):
    """GT 좌표의 ref(하악)·src(상악) 점·법선 → 모델 입력 한 쌍.

    반환 dict: ref_points, ref_normals, src_points, src_normals (float32),
              transform (4x4 float32, src 입력 → ref 입력), N_ref, N_src (GT mm → 입력, float64)
    """
    N_ref, R_ref = input_transform(ref_p, rng, rot_mode, max_deg, trans_mm, scale)
    N_src, R_src = input_transform(src_p, rng, rot_mode, max_deg, trans_mm, scale)
    T_gt = N_ref @ np.linalg.inv(N_src)
    T_gt[:3, :3] = R_ref @ R_src.T   # 회전 부분은 정확히 직교하도록 다시 씀 (scale은 서로 상쇄됨)
    return {
        'ref_points': apply(N_ref, ref_p).astype(np.float32),
        'ref_normals': (np.asarray(ref_n, np.float64) @ R_ref.T).astype(np.float32),
        'src_points': apply(N_src, src_p).astype(np.float32),
        'src_normals': (np.asarray(src_n, np.float64) @ R_src.T).astype(np.float32),
        'transform': T_gt.astype(np.float32),
        'N_ref': N_ref,
        'N_src': N_src,
    }
