"""GARF 1단계(교합면 인식 사전학습)용: 저장된 점마다 정답 교합 상태에서 상대 턱까지 거리를 계산합니다.

GARF 원본의 1단계는 '파단면 점'(다른 조각과 맞닿는 면)을 찾는 분할입니다. bite에서는 '상대 턱과 맞닿을 점'이 그 자리입니다.
라벨 기준 거리(d mm)는 학습할 때 정하도록, 여기서는 거리 자체를 저장합니다.

사용 (저장소 최상위에서, bite 환경):
    python GARF/make_contact_labels.py --workers 16
    python GARF/make_contact_labels.py --limit 20 --stats      # 일부만, 거리별 라벨 비율 출력

출력: data/garf/contact_v1/{set}.npz
    {jaw}_{ver}_d : (N_STORED,) float16, data/points/v1의 같은 키 점({jaw}_{ver}_p)에서
                    상대 턱 점(원본 full 8,192개)까지 가장 가까운 거리(mm)
    jaw = upper | lower,  ver = full | cut
- 상대 턱은 항상 full 점을 씁니다(컷은 교합면에서 먼 받침대만 자르므로 결과가 같고, 점이 더 촘촘함).
- 점 사이 간격(약 1mm)만큼 실제 표면 거리보다 크게 나올 수 있습니다. 점→점 거리라 접평면 근사보다 단순하고 부호가 없습니다.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)
from bitedata import POINTS_DIR, SPLIT_CSV  # noqa: E402

CONTACT_DIR = os.path.join(REPO_ROOT, 'data', 'garf', 'contact_v1')
OTHER = {'upper': 'lower', 'lower': 'upper'}


def contact_dist(z):
    out = {}
    trees = {jaw: cKDTree(z[f'{jaw}_full_p']) for jaw in OTHER}
    for jaw, other in OTHER.items():
        for ver in ('full', 'cut'):
            d, _ = trees[other].query(z[f'{jaw}_{ver}_p'], k=1)
            out[f'{jaw}_{ver}_d'] = d.astype(np.float16)
    return out


def _one(args):
    name, points_dir, out_dir = args
    dst = os.path.join(out_dir, name + '.npz')
    if not os.path.exists(dst):
        d = contact_dist(np.load(os.path.join(points_dir, name + '.npz')))
        tmp = dst + '.tmp.npz'
        np.savez(tmp, **d)
        os.replace(tmp, dst)
    z = np.load(dst)
    return name, {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points_dir', default=POINTS_DIR)
    ap.add_argument('--split_csv', default=SPLIT_CSV)
    ap.add_argument('--out_dir', default=CONTACT_DIR)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--stats', action='store_true', help='기준 거리별 라벨 비율 출력')
    a = ap.parse_args()

    names = pd.read_csv(a.split_csv, encoding='utf-8-sig')['set'].tolist()
    if a.limit:
        names = names[:a.limit]
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    ths = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
    frac = {k: [] for k in ('upper_full', 'lower_full', 'upper_cut', 'lower_cut')}
    with Pool(a.workers) as pool:
        for i, (name, d) in enumerate(pool.imap_unordered(_one, [(n, a.points_dir, a.out_dir) for n in names], 16)):
            if a.stats:
                for k in frac:
                    frac[k].append([(d[f'{k}_d'] < th).mean() for th in ths])
            if (i + 1) % 500 == 0:
                print(f'{i + 1}/{len(names)}  {time.time() - t0:.0f}s', flush=True)
    print(f'완료 {len(names)}세트 → {a.out_dir} ({time.time() - t0:.0f}s)')
    if a.stats:
        print('기준 거리별 라벨 1 비율 (세트 중앙값 / 10분위 / 90분위)')
        for k, v in frac.items():
            v = np.array(v)
            print(f'  {k:10s} ' + '  '.join(f'<{th}mm {np.median(v[:, j]) * 100:4.1f}% '
                                             f'({np.percentile(v[:, j], 10) * 100:.1f}~{np.percentile(v[:, j], 90) * 100:.1f})'
                                             for j, th in enumerate(ths)))


if __name__ == '__main__':
    main()
