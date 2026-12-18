"""후처리 정밀 맞춤 ①: GT 교합 통계와 'GT가 목표 함수의 최소점인가' 확인 (train 세트, 학습 없음).

실행 (저장소 최상위에서, bite 환경):
  python refine/gt_check.py --n_sets 300 --out refine/runs/gt_check
결과: {out}/gt_stats.csv (세트별 GT 교합 통계), {out}/perturb.csv (설정 × 출발점별 맞춤 전후 RMSE), {out}/summary.csv

- 출발점: gt(GT 그대로, 맞춤이 GT에서 얼마나 벗어나나), small(≤1°, ≤0.5mm), mid(≤3°, ≤1.5mm), large(≤5°, ≤3mm)
  각 출발점은 세트 이름으로 정해지는 난수(설정과 무관하게 같음).
- 판단: gt에서 벗어남이 작고(중앙값 < 0.2 mm), small·mid에서 RMSE가 줄면 목표 함수가 GT 근처에서 맞는 것.
"""
import argparse
import os
import sys
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bitedata import POINTS_DIR, SPLIT_CSV  # noqa: E402
from bitedata import refine as rf  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

STARTS = {'gt': (0, 0), 'small': (1, 0.5), 'mid': (3, 1.5), 'large': (5, 3.0)}
SETTINGS = {
    'l2': {'pull': 'l2', 'band': 1.5, 'lam_t': 0.01 * 0.16, 'lam_r': 9.0 * 0.16},   # 첫 버전 (GT에서 0.8 mm 벗어남)
    'w03': {},                                                                       # Welsch σ 0.3 mm
    'w05': {'sigma': 0.5},
    'w02': {'sigma': 0.2},
    'w03_a15': {'sigma0': 1.5, 'band': 3.0},                                         # σ 1.5 → 0.3
    'w03_pen30': {'w_pen': 30.0},
    'w03_noprior': {'lam_t': 0.0, 'lam_r': 0.0},
    'w03_a15_noprior': {'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.0, 'lam_r': 0.0},
}


def run(name):
    z = np.load(os.path.join(POINTS_DIR, name + '.npz'))
    up, lp, ln = (np.asarray(z[k], np.float64) for k in ('upper_full_p', 'lower_full_p', 'lower_full_n'))
    ln = ln / np.linalg.norm(ln, axis=1, keepdims=True)
    tree = cKDTree(lp)
    st = {'set': name, **rf.occlusion_stats(up, lp, ln, tree=tree)}
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    c = up.mean(0)
    starts = {k: (np.eye(4) if k == 'gt' else rf.random_offset(rng, c, *v)) for k, v in STARTS.items()}
    rows = []
    for sname, kw in SETTINGS.items():
        for k, A0 in starts.items():
            A, info = rf.refine(up, lp, ln, A0, tree=tree, **kw)
            rows.append({'set': name, 'setting': sname, 'start': k, 'rmse0': rf.rmse_to_gt(up, A0),
                         'rmse1': rf.rmse_to_gt(up, A), **info,
                         **{f'after_{a}': b for a, b in rf.occlusion_stats(up, lp, ln, A, tree).items()
                            if a in ('contact_frac', 'pen05_frac', 's_p01')}})
    return st, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_sets', type=int, default=300)
    ap.add_argument('--split', default='train')
    ap.add_argument('--out', default='refine/runs/gt_check')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    split = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig')
    names = sorted(split.loc[split['split'] == a.split, 'set'])
    names = list(np.random.default_rng(0).choice(names, min(a.n_sets, len(names)), replace=False))
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.workers) as pool:
        res = pool.map(run, names, chunksize=4)
    gt = pd.DataFrame([r[0] for r in res])
    pr = pd.DataFrame([x for r in res for x in r[1]])
    gt.to_csv(os.path.join(a.out, 'gt_stats.csv'), index=False, encoding='utf-8-sig')
    pr.to_csv(os.path.join(a.out, 'perturb.csv'), index=False, encoding='utf-8-sig')
    print(f'GT 교합 통계 ({len(gt)}세트, 중앙값):')
    print(gt.drop(columns='set').median().round(4).to_string())
    pr['better'] = pr['rmse1'] < pr['rmse0']
    sm = pr.groupby(['setting', 'start']).agg(rmse0=('rmse0', 'median'), rmse1=('rmse1', 'median'),
                                              rmse1_p90=('rmse1', lambda v: v.quantile(.9)),
                                              better=('better', 'mean'), iters=('iters', 'median'),
                                              pen05=('after_pen05_frac', 'median')).reset_index()
    sm.to_csv(os.path.join(a.out, 'summary.csv'), index=False, encoding='utf-8-sig')
    print('\n설정 × 출발점 (RMSE mm 중앙값, better = 맞춤 뒤 GT에 더 가까워진 세트 비율):')
    print(sm.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
