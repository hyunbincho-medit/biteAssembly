"""base 제거 방법 비교 렌더 (sap 환경). base_cut_pilot.py(평면 컷)와 teeth_seg.py(치아 마스크) 결과를 사용.

방법
  A  : 교합평면에서 d mm 고정 평면 컷 (기본 13mm)
  B1 : 적응형 평면 - 치아 정점의 교합평면 기준 가장 깊은 높이(0.5 분위)보다 margin mm 더 내려간 곳에서 평면 컷
  B2 : 거리 밴드 - 치아 정점에서 band mm 이내의 정점만 남김
  치아 분할에 실패한 악궁은 B1/B2 대신 A를 사용.
  분할 모델이 base·교합기 핀을 치아로 잘못 잡는 경우가 있어, 교합평면에서 tooth_max mm 이내의 치아 정점만 사용.
렌더 한 줄 = 세트 하나: [A 정면 | A 측면 | B1 정면 | B1 측면 | B2 정면 | B2 측면]
  남는 부분: 상악 파랑 / 하악 빨강 (치아로 분할된 부분은 밝게), 잘리는 부분: 회색

실행:
    /home/hbcho/miniconda3/envs/sap/bin/python base_cut_compare.py
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from base_cut_pilot import BASE, BLUE, CACHE, GREY, MC, RED, H, W, png, render, vnormals

LIGHT = {'upper': np.array([130, 190, 245]), 'lower': np.array([245, 140, 140])}


def masks(v, h, tooth, side, d, margin, band, tooth_max):
    """side=+1: 상악(위로 남김), -1: 하악. 반환: {방법: 남길 정점 bool}"""
    out = {'A': side * h < d}
    tooth = tooth & (side * h < tooth_max)  # 교합평면에서 먼 '치아'는 오분할로 보고 제외
    if tooth.sum() < 200:  # 분할 실패 → A 사용
        out['B1'] = out['B2'] = out['A']
        return out, False
    depth = np.percentile(side * h[tooth], 99)  # 치아가 교합평면에서 가장 멀리 간 높이
    out['B1'] = side * h < depth + margin
    dist, _ = cKDTree(v[tooth]).query(v, distance_upper_bound=band)
    out['B2'] = np.isfinite(dist)
    return out, True


def one(args):
    s, M, p0, n, d, margin, band, tooth_max, out_dir = args
    z = np.load(os.path.join(CACHE, s + '.npz'))
    sg = np.load(os.path.join(CACHE, 'seg', s + '.npz'))
    R, t = M[:3, :3], M[:3, 3]
    J, rec = {}, {'set': s}
    for pose, side, col in (('upper', 1, BLUE), ('lower', -1, RED)):
        v = z[pose + '_v'].astype(np.float64) @ R.T + t; f = z[pose + '_f'].astype(np.int64)
        tooth = sg[pose + '_fdi'] > 0
        h = (v - p0) @ n
        mk, ok = masks(v, h, tooth, side, d, margin, band, tooth_max)
        tooth = tooth & (side * h < tooth_max)
        el = np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1).mean()
        J[pose] = (v, vnormals(v, f), tooth, col, el, mk)
        rec[pose + '_seg_ok'] = ok
        for k, m in mk.items():
            rec['%s_keep_%s' % (pose, k)] = round(float(m.mean()), 3)
    box = np.concatenate([J['upper'][0][::20], J['lower'][0][::20]])
    panels = []
    for meth in ('A', 'B1', 'B2'):
        ms = []
        for pose in ('upper', 'lower'):
            v, nn, tooth, col, el, mk = J[pose]
            c = np.where(tooth[:, None], LIGHT[pose], col).astype(float)
            c[~mk[meth]] = GREY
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
    ap.add_argument('--d', type=float, default=13.0)
    ap.add_argument('--margin', type=float, default=3.0)
    ap.add_argument('--band', type=float, default=4.0)
    ap.add_argument('--tooth-max', type=float, default=15.0, help='교합평면에서 이보다 먼 치아 라벨은 오분할로 보고 무시(mm)')
    a = ap.parse_args()
    out_dir = os.path.join(a.pilot_dir, 'compare')
    os.makedirs(out_dir, exist_ok=True)
    T = pd.read_csv(a.transforms, encoding='utf-8-sig').set_index('set')
    P = pd.read_csv(os.path.join(a.pilot_dir, 'plane_cut_params.csv'), encoding='utf-8-sig')
    jobs = [(r['set'], T.loc[r['set'], MC].to_numpy(float).reshape(4, 4), r[['p0_x', 'p0_y', 'p0_z']].to_numpy(float),
             r[['n_x', 'n_y', 'n_z']].to_numpy(float), a.d, a.margin, a.band, a.tooth_max, out_dir) for _, r in P.iterrows()]
    with Pool(8) as p:
        R = pd.DataFrame(p.map(one, jobs))
    R.to_csv(os.path.join(a.pilot_dir, 'compare_keep.csv'), index=False, encoding='utf-8-sig')
    print(R.to_string())


if __name__ == '__main__':
    main()
