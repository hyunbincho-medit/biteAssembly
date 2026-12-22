"""모델 공통 평가 지표.

모든 함수는 입력 좌표(SCALE_MM으로 나눈 값) 기준 변환을 받고 mm로 되돌려 보고합니다.
- rot_err_deg: 예측 회전과 정답 회전 사이 각도(°)
- trans_err_mm: 이동 벡터 차이(mm). src 입력 좌표의 원점 = 상악 점 중심이므로 '상악 중심 위치 오차'와 같습니다.
- point_rmse_mm: 예측 자세와 정답 자세로 옮긴 상악 점들 사이 RMSE(mm)
- contact_metrics: 상악 점에서 가장 가까운 하악 점의 접평면까지 부호 거리(mm, +는 하악 바깥)로 본 근사 교합 지표
  (점 표본 기반 근사치입니다. 메쉬 기반 정밀 측정은 align/bite_tooth_pen.py를 쓰세요.)
- max_penetration_mm: Bite Finder Quality Score의 maximum_penetration에 대응. 상악 점이 하악 표면 안쪽으로
  가장 깊게 들어간 깊이(mm). 양수 = 관통 깊이, 음수 = 접촉 없이 떨어진 최소 거리. 권장 범위 0.05~0.2 mm.
  https://bitedocs.bite-finder.com/api/basics/features/quality-score/ (공통 기준: management/METRICS.md)
"""
import numpy as np
from scipy.spatial import cKDTree

from bitedata import SCALE_MM

MAX_PEN_RANGE_MM = (0.05, 0.2)   # Bite Finder 권장 범위(full-arch)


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


def max_penetration_mm(ref_points, ref_normals, src_in_ref, scale=SCALE_MM, near_mm=5.0):
    """Bite Finder maximum_penetration의 점 표본 근사(mm, + 관통 / − 틈).

    하악 표면까지 near_mm 이내인 상악 점의 부호 거리(+는 하악 바깥) 최솟값의 부호를 바꾼 값이다.
    near_mm 안에 점이 없으면 가장 가까운 거리의 음수(틈)를 낸다. near_mm보다 깊은 관통은 잡지 못한다.
    표본 간격 때문에 0.1 mm 단위 판정은 근사이며, 최종 판정은 메쉬 기반 측정과 대조한다.
    """
    ref_points = np.asarray(ref_points, np.float64)
    tree = cKDTree(ref_points)
    dist, idx = tree.query(np.asarray(src_in_ref, np.float64))
    dist = dist * scale
    signed = ((np.asarray(src_in_ref, np.float64) - ref_points[idx]) * np.asarray(ref_normals)[idx]).sum(1) * scale
    near = dist < near_mm
    if not near.any():
        return float(-dist.min())
    return float(-signed[near].min())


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
        out[f'{tag}_max_pen_mm'] = max_penetration_mm(pair['ref_points'], pair['ref_normals'],
                                                     _apply(T, pair['src_points']), scale)
    return out


def summarize(rows):
    """evaluate_pair 결과 목록 → 요약(평균·중앙값·성공률)."""
    import pandas as pd
    df = pd.DataFrame(rows)
    s = {'n': len(df)}
    for k in ('rot_err_deg', 'trans_err_mm', 'rmse_mm'):
        s[f'{k}_mean'] = df[k].mean()
        s[f'{k}_median'] = df[k].median()
    s['rmse_mm_p95'] = df['rmse_mm'].quantile(0.95)   # D-034 실패 관리(세트별 RMSE의 95% 지점)
    for th in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0):   # 0.05~0.3은 D-034 목표 추적용
        s[f'rmse<{th}mm'] = (df['rmse_mm'] < th).mean()
    for k in ('contact_frac', 'pen_frac', 'signed_p01'):
        s[f'pred_{k}_median'] = df[f'pred_{k}'].median()
        s[f'gt_{k}_median'] = df[f'gt_{k}'].median()
    lo, hi = MAX_PEN_RANGE_MM
    for tag in ('pred', 'gt'):   # 새 열이 없는 과거 행에도 동작하도록 있을 때만 집계
        c = f'{tag}_max_pen_mm'
        if c in df:
            s[f'{c}_median'] = df[c].median()
            s[f'{c}_p95'] = df[c].quantile(0.95)
            s[f'{tag}_max_pen_in_range'] = df[c].between(lo, hi).mean()
            s[f'{tag}_max_pen_over'] = (df[c] > hi).mean()
            s[f'{tag}_max_pen_gap'] = (df[c] < 0).mean()
    return s
