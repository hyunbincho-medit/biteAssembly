"""B1(적응형 평면) margin 비교 + 떨어진 조각 제거 (sap 환경).

B1: 치아 깊이(교합평면 기준 99분위) + margin mm 에서 평면 컷.
_rR: 추가로 치아 정점에서 R mm 보다 먼 정점도 제거 (잇몸 높이에서 옆/뒤로 튀어나온 base 블록 대응).
CC: 컷 후 남은 메쉬에서 치아 정점을 포함하지 않는 연결 조각(교합기 판, 핀 등)은 제거.
렌더 한 줄 = 세트 하나: [m3 | m3_r10 | m3_r6] 각 정면·측면 (모두 CC 적용)

실행:
    /home/hbcho/miniconda3/envs/sap/bin/python -I -c "import sys; sys.path.insert(0,'.'); sys.argv=['x']; import base_cut_margin as b; b.main()"
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

from base_cut_pilot import BASE, BLUE, CACHE, GREY, MC, RED, H, png, render, vnormals
from base_cut_compare import LIGHT

MARGINS = (2.0, 3.0, 4.0)
VARIANTS = (('m3', 3.0, None), ('m3_r10', 3.0, 10.0), ('m3_r6', 3.0, 6.0))


def keep_tooth_components(keep, f, tooth):
    """keep 정점 중, 치아 정점과 연결된 조각만 남김."""
    ff = f[keep[f].all(1)]
    n = len(keep)
    if len(ff) == 0:
        return keep
    e = np.concatenate([ff[:, [0, 1]], ff[:, [1, 2]], ff[:, [2, 0]]])
    g = coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    good = np.unique(lab[keep & tooth])
    return keep & np.isin(lab, good)


def one(args):
    s, M, p0, n, tooth_max, out_dir = args
    z = np.load(os.path.join(CACHE, s + '.npz'))
    sg = np.load(os.path.join(CACHE, 'seg', s + '.npz'))
    R, t = M[:3, :3], M[:3, 3]
    J, rec = {}, {'set': s}
    for pose, side, col in (('upper', 1, BLUE), ('lower', -1, RED)):
        v = z[pose + '_v'].astype(np.float64) @ R.T + t; f = z[pose + '_f'].astype(np.int64)
        if f.shape[1] == 4:
            f = f[:, 1:]
        h = (v - p0) @ n
        tooth = (sg[pose + '_fdi'] > 0) & (side * h < tooth_max)
        ok = tooth.sum() >= 200
        depth = np.percentile(side * h[tooth], 99) if ok else 13.0 - 3.0
        mk = {}
        if ok:
            dist, _ = cKDTree(v[tooth]).query(v, distance_upper_bound=max(r or 0 for _, _, r in VARIANTS) + 1)
        for name, m, r in VARIANTS:
            k = side * h < depth + m
            if ok and r is not None:
                k &= dist <= r
            mk[name] = keep_tooth_components(k, f, tooth) if ok else k
            rec['%s_keep_%s' % (pose, name)] = round(float(mk[name].mean()), 3)
        rec[pose + '_seg_ok'] = ok
        rec[pose + '_depth'] = round(float(depth), 2)
        el = np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1).mean()
        J[pose] = (v, vnormals(v, f), tooth, col, el, mk)
    box = np.concatenate([J['upper'][0][::20], J['lower'][0][::20]])
    panels = []
    for m, _, _ in VARIANTS:
        ms = []
        for pose in ('upper', 'lower'):
            v, nn, tooth, col, el, mk = J[pose]
            c = np.where(tooth[:, None], LIGHT[pose], col).astype(float)
            c[~mk[m]] = GREY
            ms.append((v, nn, c, el))
        panels += [render(ms, np.array([0, 0.15, 1.0]), np.array([0, 1.0, 0]), box),
                   render(ms, np.array([1.0, 0.15, 0.2]), np.array([0, 1.0, 0]), box)]
    sep = np.tile(np.array([120, 120, 120], np.uint8), (H, 3, 1))
    img = panels[0]
    for p in panels[1:]:
        img = np.concatenate([img, sep, p], 1)
    png(os.path.join(out_dir, s[:8] + '.png'), img)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--transforms', default=os.path.join(BASE, 'docs', 'eda_out', 'align_sample', 'align_transforms.csv'))
    ap.add_argument('--pilot-dir', default=os.path.join(BASE, 'docs', 'eda_out', 'base_cut_pilot'))
    ap.add_argument('--tooth-max', type=float, default=15.0)
    a = ap.parse_args()
    out_dir = os.path.join(a.pilot_dir, 'hybrid')
    os.makedirs(out_dir, exist_ok=True)
    T = pd.read_csv(a.transforms, encoding='utf-8-sig').set_index('set')
    P = pd.read_csv(os.path.join(a.pilot_dir, 'plane_cut_params.csv'), encoding='utf-8-sig')
    jobs = [(r['set'], T.loc[r['set'], MC].to_numpy(float).reshape(4, 4), r[['p0_x', 'p0_y', 'p0_z']].to_numpy(float),
             r[['n_x', 'n_y', 'n_z']].to_numpy(float), a.tooth_max, out_dir) for _, r in P.iterrows()]
    with Pool(8) as p:
        R = pd.DataFrame(p.map(one, jobs))
    R.to_csv(os.path.join(a.pilot_dir, 'hybrid_keep.csv'), index=False, encoding='utf-8-sig')
    print(R.to_string())


if __name__ == '__main__':
    main()
