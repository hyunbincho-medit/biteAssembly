"""세트마다 턱·버전별 메쉬 표면적(mm²)을 계산합니다 (한 번만 실행, T-014 MOCA용).

MOCA는 조각마다 토큰 수 K = clamp(round_8(10,000/m² × 면적 m²), 192, 512)를 정하고,
부품 크기 임베딩에 sqrt(면적, m)를 씁니다. bitedata의 저장 점(data/points/v1)에는 면적이 없어서
같은 메쉬(meditmesh 원본 + base_cut_apply로 자른 cut 메쉬)에서 면적만 따로 구합니다.
면적은 자세와 무관하므로 정답 교합을 입력에 노출하지 않습니다.

출력: data/moca/areas_v1.csv (utf-8-sig) — set, {upper|lower}_{full|cut}_area_mm2, status
실행 (레포 루트, bite 환경):
  ~/miniconda3/envs/bite/bin/python -m MOCA.make_areas --workers 16
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
for p in (REPO_ROOT, os.path.join(REPO_ROOT, 'align')):
    if p not in sys.path:
        sys.path.insert(0, p)

from bitedata import CLEAN_DIR  # noqa: E402
from bitedata.sampling import face_normals_areas  # noqa: E402
from base_cut_apply import apply_cut  # noqa: E402
from meditmesh import DEFAULT_DATA_ROOT, load_set  # noqa: E402

OUT_CSV = os.path.join(REPO_ROOT, 'data', 'moca', 'areas_v1.csv')
_params = None
_root = None


def _init(params_csv, data_root):
    global _params, _root
    _params = pd.read_csv(params_csv, encoding='utf-8-sig').set_index('set')
    _root = data_root


def process(name):
    try:
        row = _params.loc[name]
        meshes = load_set(name, jaws=('upper', 'lower'), data_root=_root)
        out = {'set': name, 'status': 'ok'}
        for jaw in ('upper', 'lower'):
            v, f = meshes[jaw]
            vc, fc = apply_cut(v, f, row, jaw)
            for ver, (vv, ff) in (('full', (v, f)), ('cut', (vc, fc))):
                out[f'{jaw}_{ver}_area_mm2'] = float(face_normals_areas(vv, np.asarray(ff, np.int64))[1].sum())
        return out
    except Exception as e:
        return {'set': name, 'status': f'error: {type(e).__name__}: {e}'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default=DEFAULT_DATA_ROOT)
    ap.add_argument('--out', default=OUT_CSV)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    sets = pd.read_csv(os.path.join(CLEAN_DIR, 'training_sets.csv'), encoding='utf-8-sig')['set'].tolist()
    if a.limit:
        sets = sets[:a.limit]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rows, t0 = [], time.time()
    with Pool(a.workers, initializer=_init,
              initargs=(os.path.join(CLEAN_DIR, 'base_cut_params.csv'), a.data_root)) as pool:
        for i, r in enumerate(pool.imap_unordered(process, sets, chunksize=2), 1):
            rows.append(r)
            if i % 200 == 0 or i == len(sets):
                print(f'{i}/{len(sets)} 경과 {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows).sort_values('set')
    df.to_csv(a.out, index=False, encoding='utf-8-sig')
    err = df[df['status'] != 'ok']
    print(f'완료 {len(df)}행, 오류 {len(err)} → {a.out}')
    cols = [c for c in df.columns if c.endswith('_area_mm2')]
    print(df[cols].describe().round(1).to_string())


if __name__ == '__main__':
    main()
