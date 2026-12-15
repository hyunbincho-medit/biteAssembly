"""1단계: 표본 선택 + meditMesh 디코딩 (meditmesh 환경에서 실행)

- training_sets.csv에서 표본을 고릅니다 (상하악 교체 세트 n_swap개 + 나머지).
- upper_file / lower_file 열을 그대로 읽으므로 상하악 교체가 이미 반영됩니다.
- 각 파일의 xform을 적용한 좌표를 캐시(npz)로 저장합니다. 캐시는 2·3단계가 끝나면 지워도 됩니다.

실행:
    /home/hbcho/miniconda3/envs/meditmesh/bin/python decode_sample.py
"""
import argparse
import csv
import json
import os
from multiprocessing import Pool

import numpy as np
from mesh_decoder import medit_mesh

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
DEFAULTS = dict(
    training_csv=os.path.join(BASE, 'data', 'eda_out', 'clean_all', 'training_sets.csv'),
    data_root=os.path.join(BASE, 'data', 'Scan for Labs Scan data', 'MED-95-202611-20005828'),
    out_dir=os.path.join(BASE, 'docs', 'eda_out', 'align_sample'),
    cache_dir=os.path.join(HERE, 'cache'),
)


def load_mesh(path):
    """meditMesh 파일을 읽어 xform을 적용한 (vertices, faces)를 돌려줍니다."""
    e = medit_mesh.read_triangle_mesh_entities(open(path, 'rb').read())[0]
    v = np.asarray(e['vertices'], dtype=np.float64).reshape(-1, 3)
    M = np.asarray(e['xform'], dtype=np.float64).reshape(4, 4)
    v = v @ M[:3, :3].T + M[:3, 3]
    f = np.asarray(e['faces'], dtype=np.int64).reshape(-1, 3)
    return v.astype(np.float32), f.astype(np.int32)


FILE_COLS = (('upper', 'upper_file'), ('lower', 'lower_file'), ('occ', 'occlusion_file'))


def files_json(cache_dir, s):
    """캐시 옆에 두는 원본 파일명 기록: {"upper": ..., "lower": ..., "occ": ...}"""
    return os.path.join(cache_dir, s + '.files.json')


def cached_files(cache_dir, s):
    p = files_json(cache_dir, s)
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


def decode_one(args):
    """캐시가 있고 원본 파일명이 같으면 건너뜀. 파일명이 다르면(예: 상하악 교체 여부 변경) 다시 디코딩."""
    row, data_root, cache_dir = args
    out = os.path.join(cache_dir, row['set'] + '.npz')
    want = {key: row[col] for key, col in FILE_COLS}
    have = cached_files(cache_dir, row['set'])
    if os.path.exists(out) and have == want:
        return row['set'], 'cached'
    try:
        d = {}
        for key, col in FILE_COLS:
            v, f = load_mesh(os.path.join(data_root, row['set'], row[col]))
            d[key + '_v'], d[key + '_f'] = v, f
        np.savez(out, **d)
        json.dump(want, open(files_json(cache_dir, row['set']), 'w', encoding='utf-8'), ensure_ascii=False)
        return row['set'], 're-decoded' if have else 'ok'
    except Exception as ex:  # 한 세트가 실패해도 나머지는 계속 진행
        return row['set'], 'error: ' + repr(ex)[:200]


def main():
    ap = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        ap.add_argument('--' + k.replace('_', '-'), default=v)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--n-swap', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--keep-sample', action='store_true',
                    help='기존 sample_sets.csv의 세트 목록은 유지하고 파일명·교체 여부만 training_csv 기준으로 갱신')
    ap.add_argument('--sets-csv', default=None,
                    help='표본 대신 이 CSV의 세트를 모두 디코딩 (set, upper_file, lower_file, occlusion_file 열 필요). '
                         'sample_sets.csv는 건드리지 않습니다.')
    a = ap.parse_args()

    if a.sets_csv:
        with open(a.sets_csv, encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        os.makedirs(a.cache_dir, exist_ok=True)
        print('지정 세트 %d개 디코딩' % len(rows), flush=True)
        with Pool(a.workers) as p:
            for i, (s, st) in enumerate(p.imap_unordered(decode_one, [(r, a.data_root, a.cache_dir) for r in rows])):
                if st.startswith('error') or i % 20 == 0:
                    print(i, s, st, flush=True)
        print('done', flush=True)
        return

    with open(a.training_csv, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    sample_path = os.path.join(a.out_dir, 'sample_sets.csv')
    if a.keep_sample:
        with open(sample_path, encoding='utf-8-sig', newline='') as f:
            names = [r['set'] for r in csv.DictReader(f)]
        by_set = {r['set']: r for r in rows}
        pick = [by_set[s] for s in names]
    else:
        swap = [r for r in rows if r['swap_upper_lower'] == 'True']
        keep = [r for r in rows if r['swap_upper_lower'] != 'True']
        rng = np.random.default_rng(a.seed)
        pick = [swap[i] for i in rng.choice(len(swap), a.n_swap, replace=False)]
        pick += [keep[i] for i in rng.choice(len(keep), a.n - a.n_swap, replace=False)]
        pick.sort(key=lambda r: r['set'])

    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.cache_dir, exist_ok=True)
    cols = ['set', 'swap_upper_lower', 'orientation_flipped', 'upper_file', 'lower_file', 'occlusion_file']
    with open(sample_path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(pick)
    print('표본 %d세트 (교체 %d, 방향 뒤집힘 %d)' % (len(pick), sum(r['swap_upper_lower'] == 'True' for r in pick),
                                            sum(r.get('orientation_flipped') == 'True' for r in pick)), flush=True)

    with Pool(a.workers) as p:
        for i, (s, st) in enumerate(p.imap_unordered(decode_one, [(r, a.data_root, a.cache_dir) for r in pick])):
            if st != 'cached' or i % 20 == 0:
                print(i, s, st, flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
