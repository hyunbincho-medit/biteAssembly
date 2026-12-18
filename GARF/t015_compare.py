"""T-015 동일 사례 짝 비교: 변경(B) − 비교 대상(A). t015_eval.py 결과 폴더 두 개를 받습니다.

실행: python GARF/t015_compare.py --a GARF/runs/t015/eval/t015_e002_val --b GARF/runs/t015/eval/t015_e003_val --out ...json
- variant·setting마다: 중앙값 차이와 사례 단위 짝지은 bootstrap 95% 구간(--n_boot회, seed 0), 평균 차이 구간,
  0.5 mm 넘게 좋아진·나빠진 세트 비율, 5 mm 초과 건수.
- 채택 판정(TASK 성공 기준): full·후처리 전(none) 중앙값 차이 95% 상한 < 0, full 5 mm 초과 건수 비증가(none),
  full 후처리 후(w07_a15_lp) 중앙값이 나빠지지 않음(차이 ≤ 0).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def load_rows(d, variant):
    df = pd.read_csv(os.path.join(d, f'rows_{variant}.csv'), encoding='utf-8-sig')
    return df


def paired(a, b, n_boot=2000, seed=0):
    """a, b: 같은 세트 순서의 RMSE 배열. NaN은 큰 값(100 mm)으로 둠(실패로 취급)."""
    a = np.where(np.isfinite(a), a, 100.0)
    b = np.where(np.isfinite(b), b, 100.0)
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, (n_boot, n))
    dmed = np.median(b[idx], 1) - np.median(a[idx], 1)
    dmean = b[idx].mean(1) - a[idx].mean(1)
    d = b - a
    return {'n': n, 'median_a': float(np.median(a)), 'median_b': float(np.median(b)),
            'd_median': float(np.median(b) - np.median(a)),
            'd_median_ci': [float(np.percentile(dmed, 2.5)), float(np.percentile(dmed, 97.5))],
            'd_mean': float(b.mean() - a.mean()),
            'd_mean_ci': [float(np.percentile(dmean, 2.5)), float(np.percentile(dmean, 97.5))],
            'better_0.5': float((d < -0.5).mean()), 'worse_0.5': float((d > 0.5).mean()),
            'gt5_a': int((a > 5).sum()), 'gt5_b': int((b > 5).sum())}


def compare(da, db, variants=('full', 'cut'), settings=('none', 'w07_a15_lp'), n_boot=2000, exclude=()):
    res = {'a': da, 'b': db}
    for v in variants:
        ra, rb = load_rows(da, v), load_rows(db, v)
        for s in settings:
            xa = ra[ra['setting'] == s].set_index('set')['rmse_mm']
            xb = rb[rb['setting'] == s].set_index('set')['rmse_mm']
            names = [n for n in xa.index if n in xb.index and n not in exclude]
            res[f'{v}/{s}'] = paired(xa.loc[names].to_numpy(float), xb.loc[names].to_numpy(float), n_boot)
    f0, f1 = res.get('full/none'), res.get('full/w07_a15_lp')
    res['adopt'] = bool(f0 and f1 and f0['d_median_ci'][1] < 0 and f0['gt5_b'] <= f0['gt5_a'] and f1['d_median'] <= 0)
    res['criteria'] = 'full/none 중앙값 차이 95% 상한 < 0, full/none >5mm 건수 비증가, full/w07_a15_lp 중앙값 차이 ≤ 0'
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--n_boot', type=int, default=2000)
    ap.add_argument('--variants', default='full,cut')
    a = ap.parse_args()
    res = compare(a.a, a.b, a.variants.split(','), n_boot=a.n_boot)
    txt = json.dumps(res, ensure_ascii=False, indent=1)
    print(txt)
    if a.out:
        open(a.out, 'w', encoding='utf-8').write(txt)


if __name__ == '__main__':
    main()
