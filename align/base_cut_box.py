"""base 컷 저장 방식 비교: CSV 숫자만으로 재현 가능한 컷 vs 마스크가 필요한 컷 (sap 환경).

교합평면 좌표: 원점 p0, 법선 n(하악→상악), 평면 위 축 e1(좌우)·e2(앞뒤). 모두 정렬 좌표(M_lower 적용) 기준.
  h = (v-p0)·n,  x = (v-p0)·e1,  z = (v-p0)·e2

 ① plane  : 상악 h < d_upper, 하악 h > -d_lower 만 남김.          d = 치아 깊이(99분위) + 3mm   [CSV만으로 재현]
 ② box    : ① + 치아 범위 상자(x·z의 1~99분위 ± 10mm) 안쪽만 남김.                          [CSV만으로 재현]
 ③ dist   : ① + 치아 정점에서 10mm 이내 + 치아와 연결된 조각만 남김.                       [점별 마스크 필요]
치아 분할 실패 악궁은 세 방법 모두 d = 13mm 고정 평면.
렌더 한 줄 = 세트 하나: [① | ② | ③] 각 정면·측면.  남김: 상악 파랑/하악 빨강(치아는 밝게), 제거: 회색.

출력 (eda_out/base_cut_pilot/):
  box/{set8}.png, box_keep.csv (방법별 남는 비율),
  cut_params.csv (①·② 재현용 숫자: 세트당 1줄)

실행:
    /home/hbcho/miniconda3/envs/sap/bin/python -I -c "import sys; sys.path.insert(0,'.'); sys.argv=['x']; import base_cut_box as b; b.main()"
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from base_cut_compare import LIGHT
from base_cut_margin import keep_tooth_components
from base_cut_pilot import BASE, BLUE, CACHE, GREY, MC, RED, H, png, render, vnormals

METHODS = ('plane', 'box', 'dist')


def plane_axes(n):
    """교합평면 위 축: e1 = 정렬 X를 평면에 투영(좌우), e2 = n × e1 (앞뒤)."""
    e1 = np.array([1.0, 0, 0]) - n[0] * n
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def cut(v, p0, n, e1, e2, side, prm):
    """CSV 숫자(prm)만으로 ①/② 마스크를 만듦. 전체 데이터 적용 시 로더에서 그대로 쓰는 함수."""
    q = v - p0
    keep = side * (q @ n) < prm['d']
    out = {'plane': keep}
    if np.isfinite(prm['x_min']):
        x, z = q @ e1, q @ e2
        out['box'] = keep & (x > prm['x_min']) & (x < prm['x_max']) & (z > prm['z_min']) & (z < prm['z_max'])
    else:
        out['box'] = keep
    return out


def one(args):
    s, M, p0, n, tooth_max, margin, pad, rdist, out_dir = args
    z = np.load(os.path.join(CACHE, s + '.npz'))
    sg = np.load(os.path.join(CACHE, 'seg', s + '.npz'))
    R, t = M[:3, :3], M[:3, 3]
    e1, e2 = plane_axes(n)
    J, rec, prm_row = {}, {'set': s}, {'set': s}
    for pose, side, col in (('upper', 1, BLUE), ('lower', -1, RED)):
        v = z[pose + '_v'].astype(np.float64) @ R.T + t; f = z[pose + '_f'].astype(np.int64)
        if f.shape[1] == 4:
            f = f[:, 1:]
        q = v - p0
        h = q @ n
        tooth = (sg[pose + '_fdi'] > 0) & (side * h < tooth_max)
        ok = tooth.sum() >= 200
        if ok:
            x, zz = q[tooth] @ e1, q[tooth] @ e2
            prm = {'d': float(np.percentile(side * h[tooth], 99)) + margin,
                   'x_min': float(np.percentile(x, 1)) - pad, 'x_max': float(np.percentile(x, 99)) + pad,
                   'z_min': float(np.percentile(zz, 1)) - pad, 'z_max': float(np.percentile(zz, 99)) + pad}
        else:
            prm = {'d': 13.0, 'x_min': np.nan, 'x_max': np.nan, 'z_min': np.nan, 'z_max': np.nan}
        mk = cut(v, p0, n, e1, e2, side, prm)
        if ok:
            dist, _ = cKDTree(v[tooth]).query(v, distance_upper_bound=rdist + 1)
            mk['dist'] = keep_tooth_components(mk['plane'] & (dist <= rdist), f, tooth)
        else:
            mk['dist'] = mk['plane']
        prm_row[pose + '_method'] = 'B1' if ok else 'A13'
        for k, val in prm.items():
            prm_row['%s_%s' % (pose, k)] = round(val, 3) if np.isfinite(val) else np.nan
        rec[pose + '_seg_ok'] = ok
        for k in METHODS:
            rec['%s_keep_%s' % (pose, k)] = round(float(mk[k].mean()), 3)
        el = np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1).mean()
        J[pose] = (v, vnormals(v, f), tooth, col, el, mk)
    prm_row.update({'p0_x': p0[0], 'p0_y': p0[1], 'p0_z': p0[2], 'n_x': n[0], 'n_y': n[1], 'n_z': n[2]})
    box = np.concatenate([J['upper'][0][::20], J['lower'][0][::20]])
    panels = []
    for meth in METHODS:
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
    return rec, prm_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--transforms', default=os.path.join(BASE, 'docs', 'eda_out', 'align_sample', 'align_transforms.csv'))
    ap.add_argument('--pilot-dir', default=os.path.join(BASE, 'docs', 'eda_out', 'base_cut_pilot'))
    ap.add_argument('--tooth-max', type=float, default=15.0)
    ap.add_argument('--margin', type=float, default=3.0)
    ap.add_argument('--pad', type=float, default=10.0, help='치아 범위 상자 여유(mm)')
    ap.add_argument('--rdist', type=float, default=10.0, help='③ 치아 거리 제한(mm)')
    a = ap.parse_args()
    out_dir = os.path.join(a.pilot_dir, 'box')
    os.makedirs(out_dir, exist_ok=True)
    T = pd.read_csv(a.transforms, encoding='utf-8-sig').set_index('set')
    P = pd.read_csv(os.path.join(a.pilot_dir, 'plane_cut_params.csv'), encoding='utf-8-sig')
    jobs = [(r['set'], T.loc[r['set'], MC].to_numpy(float).reshape(4, 4), r[['p0_x', 'p0_y', 'p0_z']].to_numpy(float),
             r[['n_x', 'n_y', 'n_z']].to_numpy(float), a.tooth_max, a.margin, a.pad, a.rdist, out_dir)
            for _, r in P.iterrows()]
    with Pool(8) as p:
        res = p.map(one, jobs)
    K = pd.DataFrame([r for r, _ in res])
    C = pd.DataFrame([c for _, c in res])
    K.to_csv(os.path.join(a.pilot_dir, 'box_keep.csv'), index=False, encoding='utf-8-sig')
    C.to_csv(os.path.join(a.pilot_dir, 'cut_params.csv'), index=False, encoding='utf-8-sig')
    print(K.to_string())


if __name__ == '__main__':
    main()
