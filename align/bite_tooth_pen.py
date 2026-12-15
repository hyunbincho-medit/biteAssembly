"""치아끼리 파고듦 측정 (sap 환경).

base_cut_params.py의 bite_pen_n은 메쉬 전체(받침대·교합기 부품 포함)로 잽니다. 부품이 겹쳐도 값이 커지므로,
여기서는 상악 치아 라벨 정점이 하악 메쉬 표면 안쪽으로 파고든 정도(반대 방향도)만 잽니다.
(비교 표면을 상대 치아 라벨 정점으로만 잡으면 잇몸이 빠져, 겹치지 않은 점도 엉뚱한 면 기준으로 '안쪽'이 되는 문제가 있었음)
  tooth_pen_n  : 1mm 넘게 파고든 치아 정점 수 (상→하 + 하→상)
  tooth_pen_p01: 치아 정점 부호 거리의 1분위 (mm, 음수일수록 깊게 파고듦)
  tooth_pen_frac: 파고든 치아 정점 / 상대 턱 10mm 이내 치아 정점

실행:
    /home/hbcho/miniconda3/envs/sap/bin/python -I bite_tooth_pen.py --pick-csv X --cache-dir Y --out Z
    (pick-csv: set, group 열. 디코딩 캐시와 cache-dir/seg 필요)
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_cut_params import vertex_normals  # noqa: E402

DEPTH = 1.0


def one(args):
    s, cache_dir = args
    z = np.load(os.path.join(cache_dir, s + '.npz'))
    sg = np.load(os.path.join(cache_dir, 'seg', s + '.npz'))
    V = {p: z[p + '_v'].astype(np.float64) for p in ('upper', 'lower')}
    F = {p: z[p + '_f'].astype(np.int64) for p in ('upper', 'lower')}
    Tm = {p: sg[p + '_fdi'] > 0 for p in ('upper', 'lower')}
    rec = {'set': s, 'upper_teeth': int(Tm['upper'].sum()), 'lower_teeth': int(Tm['lower'].sum())}
    if Tm['upper'].sum() < 200 or Tm['lower'].sum() < 200:
        rec.update(tooth_pen_n=np.nan, tooth_pen_p01=np.nan, tooth_pen_frac=np.nan, note='치아 분할 부족')
        return rec
    pen, near, sds = 0, 0, []
    for a, b in (('upper', 'lower'), ('lower', 'upper')):
        # 측정 점: 치아 라벨 정점만 / 비교 표면: 상대 턱 메쉬 전체 (치아만 쓰면 잇몸이 빠져 엉뚱한 면이 가장 가까운 점이 됨)
        nb = vertex_normals(V[b], F[b])
        vb = V[b]
        q = V[a][Tm[a]]
        d, i = cKDTree(vb).query(q, distance_upper_bound=10)
        ok = np.isfinite(d)
        sd = np.einsum('ij,ij->i', q[ok] - vb[i[ok]], nb[i[ok]])
        pen += int((sd < -DEPTH).sum()); near += int(ok.sum()); sds.append(sd)
    sd = np.concatenate(sds)
    rec.update(tooth_pen_n=pen, tooth_pen_p01=round(float(np.percentile(sd, 1)), 2) if len(sd) else np.nan,
               tooth_pen_frac=round(pen / near, 4) if near else np.nan, note='')
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pick-csv', required=True)
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    pick = pd.read_csv(a.pick_csv, encoding='utf-8-sig')
    with Pool(8) as p:
        R = pd.DataFrame(p.map(one, [(s, a.cache_dir) for s in pick['set']]))
    R = pick.merge(R, on='set')
    R.to_csv(a.out, index=False, encoding='utf-8-sig')
    print(R.groupby('group')[['tooth_pen_n', 'tooth_pen_frac']].describe().round(3).to_string())


if __name__ == '__main__':
    main()
