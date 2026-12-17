"""Prepare deterministic full-jaw inputs. Never open held-out test meshes."""
import argparse
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bitedata import CLEAN_DIR, SPLIT_CSV
from bitedata.poses import pose_rng
from bitedata.sampling import sample_surface
from meditmesh.reader import DEFAULT_DATA_ROOT, load_mesh

ROOT = Path('VoxelMIP')
DATA = Path(CLEAN_DIR)
CACHE = ROOT/'runs/surface-v1'
LABEL = ROOT/'runs/contact-flow-v1'
N = 65536
SEED = 2026


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def cases():
    split = pd.read_csv(SPLIT_CSV, index_col='set')
    keep = split[split.split.isin(['train', 'val'])][['split']]
    table = pd.read_csv(DATA/'training_sets.csv', index_col='set')
    assert keep.index.is_unique and table.index.is_unique
    assert keep.split.value_counts().to_dict() == {'train': 3419, 'val': 428}
    return keep.join(table[['lower_file','upper_file']]).sort_index()


def prepare(task):
    name, split, lower, upper, contact = task
    p = CACHE/(name+'.npz')
    target = LABEL/(name+'.npz')
    need_normals = split == 'val'
    if not p.exists() or (need_normals and not target.exists()):
        arrays, labels = {}, {}
        for j, filename in zip('lu', (lower, upper)):
            v, f, m = load_mesh(Path(DEFAULT_DATA_ROOT)/name/filename, return_xform=True)
            c = v.mean(0)
            x, normal = sample_surface(v-c, f, N+8192, pose_rng(name+':'+j, SEED))
            arrays.update({j:x, j+'_center':c, j+'_matrix':m,
                           j+'_radius':np.linalg.norm(v-c, axis=1).max()})
            if need_normals:
                labels[j+'_n'] = normal[N:]
        if not p.exists():
            write(p, arrays)
        else:
            with np.load(p) as z:
                for j in 'lu':
                    np.testing.assert_allclose(z[j], arrays[j], atol=1e-5)
    else:
        labels = {}
    with np.load(p) as z:
        points = [z[j].astype(float)+z[j+'_center'] for j in 'lu']
    assert all(a.shape==(N+8192,3) and np.isfinite(a).all() for a in points)
    stats = []
    if contact and not target.exists():
        for j, a, b in zip('lu', points, points[::-1]):
            # Opposite full surface in the recorded bite, no cut or relative pose as input.
            distance = cKDTree(b[:N]).query(a[:N],distance_upper_bound=2.)[0]
            labels[j] = distance < 2.
            stats.append(labels[j].mean())
    if labels:
        write(target, labels)
    return sha(p), stats


def write(path, data):
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez(f, **data)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--contact', action='store_true')
    args = parser.parse_args()
    start = time.time()
    CACHE.mkdir(exist_ok=True,parents=True)
    LABEL.mkdir(exist_ok=True,parents=True)
    records = cases()
    tasks = [(*r,args.contact) for r in records.itertuples(name=None)]
    hashes, rates = [], []
    with Pool(8) as pool:
        for i,(digest,stats) in enumerate(pool.imap(prepare,tasks,chunksize=2),1):
            hashes.append(digest)
            rates.extend(stats)
            if i%128==0:
                print(i, round(time.time()-start,1),flush=True)
    for name, split, *_ in tasks:
        if args.contact or split=='val':
            with np.load(LABEL/(name+'.npz')) as z:
                for j in 'lu':
                    if args.contact:
                        assert z[j].shape==(N,)
                    if split=='val':
                        assert z[j+'_n'].shape==(8192,3)
    result = dict(records=len(hashes), split=sha(SPLIT_CSV),
                  surfaces=hashlib.sha256(''.join(hashes).encode()).hexdigest(),
                  contact=args.contact, positive=float(np.mean(rates)) if rates else None,
                  seconds=time.time()-start)
    print(result)
    (args.run/'cache.json').write_text(json.dumps(result, indent=2))


if __name__=='__main__':
    main()
