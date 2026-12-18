"""두 모델의 세트별 평가 CSV(eval_bite.py 형식)를 같은 세트끼리 짝지어 비교합니다 (T-014 판정 기준).

- RMSE 중앙값 차이(A − B)와 사례 짝 bootstrap 95% 구간 (세트를 복원 추출, 기본 10,000회, seed 0)
- 평균·p95 차이, 1/2/5 mm 미만 비율, 회전 90° 초과율과 그 차이의 bootstrap 구간
- NaN 예측은 실패로 분모에 남깁니다 (RMSE = inf로 두어 중앙값·비율에 반영, 평균에서는 제외하고 수를 따로 보고)

실행: python MOCA/compare_bite.py A.csv B.csv [--names MOCA,RPF] [--out out.json]
"""
import argparse
import json

import numpy as np
import pandas as pd


def load(path):
    df = pd.read_csv(path, encoding='utf-8-sig')
    if 'nan' in df:
        bad = df['nan'].fillna(False).astype(bool)
        df.loc[bad, ['rmse_mm', 'rot_err_deg', 'trans_err_mm']] = np.inf
    return df.set_index('set')


def stats(r, rot):
    fin = np.isfinite(r)
    return {'n': int(len(r)), 'n_nan': int((~fin).sum()), 'median': float(np.median(r)),
            'mean': float(r[fin].mean()), 'p95': float(np.percentile(r, 95)),
            **{f'<{t}mm': float((r < t).mean()) for t in (1, 2, 5)}, 'rot>90': float((rot > 90).mean()),
            'rot_median': float(np.median(rot)), }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--names', default='A,B')
    ap.add_argument('--n_boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    na, nb = a.names.split(',')
    A, B = load(a.a), load(a.b)
    common = A.index.intersection(B.index)
    if len(common) != len(A) or len(common) != len(B):
        print(f'주의: 세트 수 A {len(A)}, B {len(B)}, 공통 {len(common)}')
    A, B = A.loc[common], B.loc[common]
    ra, rb = A['rmse_mm'].values, B['rmse_mm'].values
    oa, ob = A['rot_err_deg'].values, B['rot_err_deg'].values
    rng = np.random.default_rng(a.seed)
    idx = rng.integers(0, len(common), size=(a.n_boot, len(common)))
    dmed = np.median(ra[idx], axis=1) - np.median(rb[idx], axis=1)
    dfail = (oa[idx] > 90).mean(1) - (ob[idx] > 90).mean(1)
    fin = np.isfinite(ra) & np.isfinite(rb)
    res = {
        na: stats(ra, oa), nb: stats(rb, ob), 'n_common': int(len(common)),
        'median_diff': float(np.median(ra) - np.median(rb)),
        'median_diff_ci95': [float(np.percentile(dmed, 2.5)), float(np.percentile(dmed, 97.5))],
        'rot90_diff': float((oa > 90).mean() - (ob > 90).mean()),
        'rot90_diff_ci95': [float(np.percentile(dfail, 2.5)), float(np.percentile(dfail, 97.5))],
        'paired_diff_median': float(np.median(ra[fin] - rb[fin])),
        'a_better_frac': float((ra < rb).mean()),
        'improvement_candidate': bool(np.percentile(dmed, 97.5) < 0 and (oa > 90).mean() <= (ob > 90).mean()),
    }
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(res, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
