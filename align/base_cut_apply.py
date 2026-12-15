"""base 컷 적용 (numpy만 사용). base_cut_params.csv 한 줄로 원본 메쉬에서 base를 잘라냄.

모든 숫자는 원본 메쉬 좌표(meditMesh xform 적용 후, 정렬 전) 기준입니다.
  q = v - p0,  h = q·n (n: 하악→상악),  x = q·e1,  z = q·e2  (e2 = n × e1)
  상악: h <  upper_d,  하악: -h < lower_d  인 정점만 남김
  method가 B1이면 추가로 x_min < x < x_max, z_min < z < z_max (치아 범위 상자) 안쪽만 남김
  method가 A13이면(치아 분할 실패) 평면만 사용 (d = 13mm)
  method가 NONE이면(정렬 보정 후에도 위아래 뒤집힘) 자르지 않음

사용 예:
    import pandas as pd
    from base_cut_apply import cut_mask, apply_cut
    row = pd.read_csv('base_cut_params.csv', encoding='utf-8-sig').set_index('set').loc['set_0001_...']
    v2, f2 = apply_cut(v, f, row, 'lower')        # 잘린 메쉬
    keep = cut_mask(v, row, 'lower')               # 정점별 남김 여부
"""
import numpy as np


def plane_frame(row):
    p0 = np.array([row['p0_x'], row['p0_y'], row['p0_z']], float)
    n = np.array([row['n_x'], row['n_y'], row['n_z']], float)
    e1 = np.array([row['e1_x'], row['e1_y'], row['e1_z']], float)
    return p0, n, e1, np.cross(n, e1)


def cut_mask(v, row, pose):
    """v: 원본 좌표 정점 (N,3). pose: 'upper' | 'lower'. 반환: 남길 정점 bool (N,)"""
    p0, n, e1, e2 = plane_frame(row)
    if row[pose + '_method'] == 'NONE':  # 컷 기준을 믿을 수 없는 세트: 자르지 않음
        return np.ones(len(v), bool)
    side = 1.0 if pose == 'upper' else -1.0
    q = np.asarray(v, float) - p0
    keep = side * (q @ n) < float(row[pose + '_d'])
    if row[pose + '_method'] == 'B1':
        x, z = q @ e1, q @ e2
        keep &= (x > row[pose + '_x_min']) & (x < row[pose + '_x_max']) & \
                (z > row[pose + '_z_min']) & (z < row[pose + '_z_max'])
    return keep


def apply_cut(v, f, row, pose):
    """세 꼭짓점이 모두 남는 면만 유지하고 정점 번호를 다시 매김. 반환: (v_cut, f_cut)"""
    keep = cut_mask(v, row, pose)
    f = np.asarray(f)
    f = f[keep[f].all(1)]
    idx = -np.ones(len(keep), np.int64)
    idx[keep] = np.arange(keep.sum())
    return np.asarray(v)[keep], idx[f]
