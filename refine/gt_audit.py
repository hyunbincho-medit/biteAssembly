"""데이터 점검: GT 교합 상태의 이상 신호 (모델 없음, 4,275세트 전체).

실행 (저장소 최상위에서): python refine/gt_audit.py --out refine/runs/gt_audit.csv
- 점 기반 (data/points/v1, full, 턱당 8,192점): 상악 점 → 하악 접평면 부호 거리(mm, +는 바깥)
    near_frac(2mm 안 점 비율), contact_frac(|거리|<0.3mm), pen05_frac(<-0.5mm), s_p01, gap_min(가장 가까운 점 거리)
    contact_shift: 접촉점(|거리|<0.3mm) 중심이 하악 근접점(2mm 안) 중심에서 교합평면 방향으로 떨어진 거리 / 근접점 퍼짐(RMS).
                   크면 한쪽(좌·우·앞)만 닿음.
- 메쉬 기반 (data/eda_out/clean_all/base_cut_qc.csv): bite_pen_n, bite_pen_p01, bite_misaligned, bite_review
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bitedata import POINTS_DIR, REPO_ROOT, SPLIT_CSV  # noqa: E402
from bitedata import refine as rf  # noqa: E402

PARAMS = os.path.join(REPO_ROOT, 'data', 'eda_out', 'clean_all', 'base_cut_params.csv')
QC = os.path.join(REPO_ROOT, 'data', 'eda_out', 'clean_all', 'base_cut_qc.csv')


def run(args):
    name, n = args
    z = np.load(os.path.join(POINTS_DIR, name + '.npz'))
    up, lp, ln = (np.asarray(z[k], np.float64) for k in ('upper_full_p', 'lower_full_p', 'lower_full_n'))
    ln = ln / np.linalg.norm(ln, axis=1, keepdims=True)
    tree = cKDTree(lp)
    st = rf.occlusion_stats(up, lp, ln, tree=tree)
    d, s, _ = rf.signed(tree, lp, ln, up)
    near = d < 2.0
    con = near & (np.abs(s) < 0.3)
    shift = np.nan
    if con.sum() >= 3 and near.sum() >= 10:
        P = np.eye(3) - np.outer(n, n)                       # 교합평면으로 투영
        a, b = up[near] @ P, up[con] @ P
        spread = np.sqrt(((a - a.mean(0)) ** 2).sum(1).mean())
        shift = float(np.linalg.norm(b.mean(0) - a.mean(0)) / spread)
    return {'set': name, **st, 'gap_min': float(d.min()), 'n_contact': int(con.sum()), 'contact_shift': shift}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='refine/runs/gt_audit.csv')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    split = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig')
    prm = pd.read_csv(PARAMS, encoding='utf-8-sig').set_index('set')
    jobs = [(s, prm.loc[s, ['n_x', 'n_y', 'n_z']].to_numpy(float)) for s in split['set']]
    with Pool(a.workers) as pool:
        rows = pool.map(run, jobs, chunksize=16)
    df = split.merge(pd.DataFrame(rows), on='set')
    qc = pd.read_csv(QC, encoding='utf-8-sig')
    df = df.merge(qc[['set'] + [c for c in ('bite_pen_n', 'bite_pen_p01', 'bite_misaligned', 'bite_review') if c in qc]],
                  on='set', how='left')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False, encoding='utf-8-sig')
    print(df.describe(percentiles=[.01, .05, .5, .95, .99]).T.round(3).to_string())
    print(df.groupby('split')[['bite_review', 'bite_misaligned', 'pen_candidate']].sum())


if __name__ == '__main__':
    main()
