"""세트 단위 학습/검증/테스트 분할을 만들고 CSV로 고정합니다 (모든 모델 공통).

- 비율 80/10/10, seed 고정.
- 교합 품질 미결정 후보(치아 기준 걸림 29세트: tooth_pen_n ≥ 1000 그리고 tooth_pen_p01 ≤ −2mm)는 테스트에서 뺍니다.
  학습·검증에는 들어갈 수 있고, pen_candidate 열로 표시합니다.

실행: python -m bitedata.make_split  →  bitedata/splits/split_v1.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

from . import CLEAN_DIR, SPLIT_CSV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--val', type=float, default=0.1)
    ap.add_argument('--test', type=float, default=0.1)
    ap.add_argument('--out', default=SPLIT_CSV)
    a = ap.parse_args()

    sets = pd.read_csv(os.path.join(CLEAN_DIR, 'training_sets.csv'), encoding='utf-8-sig')
    pen = pd.read_csv(os.path.join(CLEAN_DIR, 'tooth_pen_all.csv'), encoding='utf-8-sig')
    cand = set(pen.loc[(pen['tooth_pen_n'] >= 1000) & (pen['tooth_pen_p01'] <= -2), 'set'])
    cand &= set(sets['set'])

    df = sets[['set', 'orientation_flipped']].copy()
    df['pen_candidate'] = df['set'].isin(cand)
    df = df.sort_values('set').reset_index(drop=True)
    n = len(df)
    n_test, n_val = round(n * a.test), round(n * a.val)

    rng = np.random.default_rng(a.seed)
    pool = df.index[~df['pen_candidate']].to_numpy()
    test_idx = rng.choice(pool, n_test, replace=False)
    rest = np.setdiff1d(df.index.to_numpy(), test_idx)
    val_idx = rng.choice(rest, n_val, replace=False)
    df['split'] = 'train'
    df.loc[val_idx, 'split'] = 'val'
    df.loc[test_idx, 'split'] = 'test'

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df[['set', 'split', 'pen_candidate', 'orientation_flipped']].to_csv(a.out, index=False, encoding='utf-8-sig')
    print(f'미결정 후보 {len(cand)}세트 (테스트 제외)')
    print(pd.crosstab(df['split'], df['pen_candidate'], margins=True))
    print(f'→ {a.out}')


if __name__ == '__main__':
    main()
