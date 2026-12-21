"""bitedata.extract_points(수정 없음)의 세트 처리 함수를 지정 분할의 세트에만 적용해 로컬 점 자료를 만듭니다 (T-018 로컬 검증용).

표준 경로(data/points/v1)는 쓰지 않고 기본 GARF/runs/torchscript/points_v1_local/에 저장합니다. 서버 판과의 동일성은
reference.npz·원본 입력 대조로 따로 확인합니다.
  python GARF/torchscript/extract_val_points.py --subset val --workers 8
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
import pandas as pd  # noqa: E402
from bitedata import CLEAN_DIR, N_STORED, SPLIT_CSV  # noqa: E402
from bitedata import extract_points as ep  # noqa: E402

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--subset', default='val')
    ap.add_argument('--out_dir', default=os.path.join(REPO, 'GARF', 'runs', 'torchscript', 'points_v1_local'))
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    split = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig')
    sets = split.loc[split['split'] == a.subset, 'set'].tolist()
    if a.limit:
        sets = sets[:a.limit]
    cfg = {'out_dir': a.out_dir, 'n_points': N_STORED, 'seed': 0, 'data_root': ep.DEFAULT_DATA_ROOT, 'overwrite': False}
    rows, t0 = [], time.time()
    with Pool(a.workers, initializer=ep._init, initargs=(os.path.join(CLEAN_DIR, 'base_cut_params.csv'), cfg)) as pool:
        for i, r in enumerate(pool.imap_unordered(ep.process, sets, chunksize=2), 1):
            rows.append(r)
            if i % 50 == 0 or i == len(sets):
                print(f'{i}/{len(sets)} 오류 {sum(x["status"] not in ("ok", "skip") for x in rows)} {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows).sort_values('set')
    df.to_csv(os.path.join(a.out_dir, f'manifest_{a.subset}.csv'), index=False, encoding='utf-8-sig')
    print(df['status'].value_counts().to_string())
