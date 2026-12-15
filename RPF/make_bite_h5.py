"""bitedata 점군(data/points/v1)을 RPF가 읽는 HDF5 한 파일로 바꿉니다.

사용 (저장소 최상위에서):
    python RPF/make_bite_h5.py                       # → data/rpf/bite.hdf5
    python RPF/make_bite_h5.py --limit 20 --out /tmp/bite_small.hdf5   # 일부만 (확인용)

HDF5 구조 (RPF dataset_process/README.md의 형식)
    data_split/bite/{train,val,test}   조각 키 목록 "bite/<세트>/<버전>"
    bite/<세트>/<버전>/0/{vertices,normals}   하악 (기준 턱, ref)
    bite/<세트>/<버전>/1/{vertices,normals}   상악 (움직일 턱, src)

- 버전: full(원본 점) / cut(기저부 자른 점). 두 버전을 서로 다른 조각으로 넣습니다.
  BiTr에서 cut_prob=0.5로 섞던 것과 같은 효과입니다.
- 좌표: 교합 상태 그대로인 정답 좌표(mm)를 SCALE_MM(50)으로 나눈 값. RPF는 점군 크기(scale)를
  모델 입력으로 쓰므로, 공개 가중치가 본 물체 크기(대략 1 안팎)에 맞추려고 나눕니다.
- faces는 넣지 않습니다. RPF는 faces가 없으면 저장된 점에서 뽑아 씁니다(메쉬 재샘플링 없음).
- 분할: bitedata/splits/split_v1.csv 그대로 (train 3,419 / val 428 / test 428 세트).
  RPF의 test 단계는 'val' 목록을 읽으므로, test 평가는 따로 만든 평가 스크립트에서 합니다.
"""
import argparse
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bitedata import POINTS_DIR, REPO_ROOT, SCALE_MM, SPLIT_CSV  # noqa: E402

DATASET = 'bite'
VARIANTS = ('full', 'cut')
PARTS = (('0', 'lower'), ('1', 'upper'))   # RPF는 부품 이름 순서로 읽음 → 0=하악


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points_dir', default=POINTS_DIR)
    ap.add_argument('--split_csv', default=SPLIT_CSV)
    ap.add_argument('--out', default=os.path.join(REPO_ROOT, 'data', 'rpf', f'{DATASET}.hdf5'))
    ap.add_argument('--limit', type=int, default=0, help='분할마다 앞에서 N세트만 (확인용)')
    a = ap.parse_args()

    split = pd.read_csv(a.split_csv, encoding='utf-8-sig')
    if a.limit:
        split = split.groupby('split', sort=False).head(a.limit)
    missing = [s for s in split['set'] if not os.path.exists(os.path.join(a.points_dir, f'{s}.npz'))]
    if missing:
        sys.exit(f'점군 파일이 없는 세트 {len(missing)}개 (예: {missing[:3]}). '
                 f'먼저 python -m bitedata.extract_points 를 실행하세요.')

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + '.tmp'
    t0 = time.time()
    with h5py.File(tmp, 'w') as h5:
        h5.attrs['scale_mm'] = SCALE_MM
        h5.attrs['points_dir'] = os.path.relpath(a.points_dir, REPO_ROOT)
        h5.attrs['split_csv'] = os.path.relpath(a.split_csv, REPO_ROOT)
        h5.attrs['parts'] = '0=lower(ref), 1=upper(src)'
        root = h5.create_group(DATASET)
        for i, s in enumerate(split['set']):
            z = np.load(os.path.join(a.points_dir, f'{s}.npz'))
            g_set = root.create_group(s)
            for v in VARIANTS:
                g_v = g_set.create_group(v)
                for idx, jaw in PARTS:
                    g = g_v.create_group(idx)
                    g.create_dataset('vertices', data=(z[f'{jaw}_{v}_p'] / SCALE_MM).astype(np.float32))
                    g.create_dataset('normals', data=z[f'{jaw}_{v}_n'].astype(np.float32))
            if (i + 1) % 500 == 0:
                print(f'{i + 1}/{len(split)}  경과 {time.time() - t0:.0f}s', flush=True)

        sg = h5.create_group('data_split').create_group(DATASET)
        for name in ('train', 'val', 'test'):
            keys = [f'{DATASET}/{s}/{v}' for s in split.loc[split['split'] == name, 'set'] for v in VARIANTS]
            sg.create_dataset(name, data=[k.encode() for k in keys])
            print(f'{name}: {len(keys) // len(VARIANTS)}세트 → 조각 {len(keys)}개')
    os.replace(tmp, a.out)
    print(f'저장: {a.out} ({os.path.getsize(a.out) / 1e9:.2f} GB, {time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
