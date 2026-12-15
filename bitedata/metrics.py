"""모델 공통 평가 지표.

모든 함수는 입력 좌표(SCALE_MM으로 나눈 값) 기준 변환을 받고 mm로 되돌려 보고합니다.
- rot_err_deg: 예측 회전과 정답 회전 사이 각도(°)
- trans_err_mm: 이동 벡터 차이(mm). src 입력 좌표의 원점 = 상악 점 중심이므로 '상악 중심 위치 오차'와 같습니다.
- point_rmse_mm: 예측 자세와 정답 자세로 옮긴 상악 점들 사이 RMSE(mm)
- contact_metrics: 상악 점에서 가장 가까운 하악 점의 접평면까지 부호 거리(mm, +는 하악 바깥)로 본 근사 교합 지표
  (점 표본 기반 근사치입니다. 메쉬 기반 정밀 측정은 align/bite_tooth_pen.py를 쓰세요.)
"""
import numpy as np
from scipy.spatial import cKDTree

from . import SCALE_MM


def rot_err_deg(R_pred, R_gt):
    c = (np.trace(np.asarray(R_gt).T @ np.asarray(R_pred)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def trans_err_mm(T_pred, T_gt, scale=SCALE_MM):
    return float(np.linalg.norm(np.asarray(T_pred)[:3, 3] - np.asarray(T_gt)[:3, 3]) * scale)


def _apply(T, p):
    T = np.asarray(T, np.float64)
    return np.asarray(p, np.float64) @ T[:3, :3].T + T[:3, 3]


def point_rmse_mm(src_points, T_pred, T_gt, scale=SCALE_MM):
    d = _apply(T_pred, src_points) - _apply(T_gt, src_points)
    return float(np.sqrt((d ** 2).sum(1).mean()) * scale)


def contact_metrics(ref_points, ref_normals, src_in_ref, scale=SCALE_MM, near_mm=2.0, contact_mm=0.3, pen_mm=0.5):
    """src_in_ref: ref 입력 좌표로 옮긴 상악 점.

    반환: contact_frac (가까운 점 중 |부호 거리| < contact_mm 비율, 상악 점 전체 대비),
          pen_frac (부호 거리 < -pen_mm 비율, 상악 점 전체 대비), signed_p01 (가까운 점 부호 거리 1분위, mm)
    """
    tree = cKDTree(np.asarray(ref_points, np.float64))
    dist, idx = tree.query(np.asarray(src_in_ref, np.float64))
    dist = dist * scale
    signed = ((np.asarray(src_in_ref) - ref_points[idx]) * ref_normals[idx]).sum(1) * scale
    near = dist < near_mm
    return {
        'contact_frac': float(np.mean(near & (np.abs(signed) < contact_mm))),
        'pen_frac': float(np.mean(near & (signed < -pen_mm))),
        'signed_p01': float(np.percentile(signed[near], 1)) if near.any() else float('nan'),
    }


def evaluate_pair(pair, T_pred, scale=SCALE_MM):
    """make_pair 결과와 예측 변환(4x4, src 입력 → ref 입력)으로 지표 한 줄을 만듭니다. 정답 자세의 교합 지표도 함께 냅니다."""
    T_gt = pair['transform'].astype(np.float64)
    T_pred = np.asarray(T_pred, np.float64)
    out = {
        'rot_err_deg': rot_err_deg(T_pred[:3, :3], T_gt[:3, :3]),
        'trans_err_mm': trans_err_mm(T_pred, T_gt, scale),
        'rmse_mm': point_rmse_mm(pair['src_points'], T_pred, T_gt, scale),
    }
    for tag, T in (('pred', T_pred), ('gt', T_gt)):
        for k, v in contact_metrics(pair['ref_points'], pair['ref_normals'], _apply(T, pair['src_points']), scale).items():
            out[f'{tag}_{k}'] = v
    return out


def summarize(rows):
    """evaluate_pair 결과 목록 → 요약(평균·중앙값·성공률)."""
    import pandas as pd
    df = pd.DataFrame(rows)
    s = {'n': len(df)}
    for k in ('rot_err_deg', 'trans_err_mm', 'rmse_mm'):
        s[f'{k}_mean'] = df[k].mean()
        s[f'{k}_median'] = df[k].median()
    for th in (0.5, 1.0, 2.0, 5.0):
        s[f'rmse<{th}mm'] = (df['rmse_mm'] < th).mean()
    for k in ('contact_frac', 'pen_frac', 'signed_p01'):
        s[f'pred_{k}_median'] = df[f'pred_{k}'].median()
        s[f'gt_{k}_median'] = df[f'gt_{k}'].median()
    return s
