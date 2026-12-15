"""학습 세트 전체의 점·법선을 미리 뽑아 저장합니다 (한 번만 실행).

세트마다 data/points/v1/{set}.npz 하나:
  {jaw}_{ver}_p, {jaw}_{ver}_n : (N_STORED, 3) float32, GT 좌표(mm)의 점과 면 법선
  jaw = upper | lower,  ver = full(원본 메쉬) | cut(base_cut_params.csv로 base를 자른 메쉬)
요약은 data/points/v1/manifest.csv (utf-8-sig).

실행 예 (레포 루트에서):
  python -m bitedata.extract_points --workers 16
  python -m bitedata.extract_points --limit 4 --workers 2    # 시험
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd

from . import CLEAN_DIR, N_STORED, POINTS_DIR, REPO_ROOT
from .poses import pose_rng
from .sampling import sample_surface

sys.path.insert(0, os.path.join(REPO_ROOT, 'align'))
from base_cut_apply import apply_cut  # noqa: E402

from meditmesh import DEFAULT_DATA_ROOT, load_set  # noqa: E402

_params = None
_cfg = None


def _init(params_csv, cfg):
    global _params, _cfg
    _params = pd.read_csv(params_csv, encoding='utf-8-sig').set_index('set')
    _cfg = cfg


def process(name):
    out_path = os.path.join(_cfg['out_dir'], name + '.npz')
    if os.path.exists(out_path) and not _cfg['overwrite']:
        return {'set': name, 'status': 'skip'}
    t0 = time.time()
    try:
        rng = pose_rng(name, _cfg['seed'])
        row = _params.loc[name]
        meshes = load_set(name, jaws=('upper', 'lower'), data_root=_cfg['data_root'])
        arrs, info = {}, {'set': name, 'status': 'ok'}
        for jaw in ('upper', 'lower'):
            v, f = meshes[jaw]
            vc, fc = apply_cut(v, f, row, jaw)
            info[f'{jaw}_nv'] = len(v)
            info[f'{jaw}_cut_keep'] = round(len(vc) / len(v), 4)
            info[f'{jaw}_method'] = row[f'{jaw}_method']
            for ver, (vv, ff) in (('full', (v, f)), ('cut', (vc, fc))):
                p, n = sample_surface(vv, ff, _cfg['n_points'], rng)
                arrs[f'{jaw}_{ver}_p'] = p
                arrs[f'{jaw}_{ver}_n'] = n
        tmp = out_path + '.tmp.npz'
        np.savez(tmp, **arrs)
        os.replace(tmp, out_path)
        info['sec'] = round(time.time() - t0, 2)
        return info
    except Exception as e:  # 한 세트 실패가 전체를 멈추지 않도록 기록만 함
        return {'set': name, 'status': f'error: {type(e).__name__}: {e}'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default=DEFAULT_DATA_ROOT)
    ap.add_argument('--out_dir', default=POINTS_DIR)
    ap.add_argument('--n_points', type=int, default=N_STORED)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0, help='앞에서 몇 세트만 (시험용)')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    sets = pd.read_csv(os.path.join(CLEAN_DIR, 'training_sets.csv'), encoding='utf-8-sig')['set'].tolist()
    if a.limit:
        sets = sets[:a.limit]
    cfg = {'out_dir': a.out_dir, 'n_points': a.n_points, 'seed': a.seed, 'data_root': a.data_root, 'overwrite': a.overwrite}
    params_csv = os.path.join(CLEAN_DIR, 'base_cut_params.csv')

    rows, t0 = [], time.time()
    with Pool(a.workers, initializer=_init, initargs=(params_csv, cfg)) as pool:
        for i, r in enumerate(pool.imap_unordered(process, sets, chunksize=2), 1):
            rows.append(r)
            if i % 100 == 0 or i == len(sets):
                n_err = sum(not x['status'] in ('ok', 'skip') for x in rows)
                print(f'{i}/{len(sets)}  오류 {n_err}  경과 {time.time() - t0:.0f}s', flush=True)

    man_path = os.path.join(a.out_dir, 'manifest.csv')
    df = pd.DataFrame(rows)
    if os.path.exists(man_path):  # 이전 실행 기록과 합침 (skip 행은 이전 기록 유지)
        old = pd.read_csv(man_path, encoding='utf-8-sig')
        df = pd.concat([old[~old['set'].isin(df.loc[df['status'] != 'skip', 'set'])], df[df['status'] != 'skip']])
    df.sort_values('set').to_csv(man_path, index=False, encoding='utf-8-sig')
    errs = df[~df['status'].isin(['ok', 'skip'])]
    print(f'완료: {len(df)}행, 오류 {len(errs)}  → {man_path}')
    if len(errs):
        print(errs[['set', 'status']].to_string(index=False))


if __name__ == '__main__':
    main()
