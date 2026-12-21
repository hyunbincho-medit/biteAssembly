"""T-017 train-only evaluator. Run from repository root on machine 75."""
import ast
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation
from bitedata import refine as rf, SPLIT_CSV
from bitedata.sampling import sample_surface
from meditmesh import DEFAULT_DATA_ROOT, DEFAULT_SETS_CSV, load_mesh
from .baseline import W07, predict, rigid

ROOT = Path('refine/runs/T-017')
LEVELS = [(0, 0), (.1, .1), (.25, .25), (.5, .5), (1, 1), (2, 3), (5, 5), (10, 10)]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, sort_keys=True, default=float))
    tmp.replace(path)


def table(filename):
    with open(filename, encoding='utf-8-sig') as f:
        return {r['set']: r for r in csv.DictReader(f)}


def inputs(n):
    split = table(SPLIT_CSV)
    rows = table(DEFAULT_SETS_CSV)
    train = sorted(k for k in split if split[k]['split'] == 'train')
    assert len(train) == 3419 and split.keys() == rows.keys()
    chosen = np.random.default_rng(17).choice(train, n, replace=False)
    return [[Path(DEFAULT_DATA_ROOT) / k / rows[k][j + '_file'] for j in ('upper', 'lower')]
            for k in chosen]


def load(paths, i):
    rng = np.random.default_rng([17, i])
    meshes, points, normals, matrices = [], [], [], []
    for p in paths:
        v, f, m = load_mesh(p, apply_xform=False, return_xform=True)
        assert rigid(m)
        x, n = sample_surface(v, f, 8192, rng)
        meshes.append((v, f))
        points.append(x.astype(float))
        normals.append(n.astype(float))
        matrices.append(m)
    return meshes, points, normals, matrices


def perturb(center, level, mode, translation, axis):
    mm, degrees = LEVELS[level]
    d = np.eye(4)
    if mode != 't':
        d[:3, :3] = Rotation.from_rotvec(np.deg2rad(degrees) * axis).as_matrix()
    d[:3, 3] = center - d[:3, :3] @ center
    if mode != 'r':
        d[:3, 3] += translation * mm
    return d


def rms(a, b):
    return np.sqrt(np.mean(np.sum((a - b)**2, axis=1)))


def dispatch(record):
    return predict(*(record[k] for k in ('upper', 'lower', 'normals', 'initial')))


def check(data, i):
    _, (up, lp), (_, ln), (u, l) = data
    # Read the control directly from the legacy script, without executing its evaluator.
    node = next(s for s in ast.parse(Path('refine/apply_garf.py').read_text()).body
                if isinstance(s, ast.Assign) and s.targets[0].id == 'SETTINGS')
    params = ast.literal_eval(node.value)['w07_a15_lp']
    assert params == W07
    gt = np.linalg.inv(l) @ u
    q = rf.apply(gt, up)
    a0 = perturb(q.mean(0), 4, 'both', np.eye(3)[0], np.eye(3)[1]) @ gt
    record = dict(upper=up, lower=lp, normals=ln, initial=a0, gt=gt)
    pred, info = dispatch(record)
    assert 'iters' in info
    del record['gt']
    removed = dispatch(record)[0]
    record.update(gt=np.full((4, 4), np.nan), occlusion=None, case='decoy')
    replaced = dispatch(record)[0]
    assert np.array_equal(pred, removed) and np.array_equal(pred, replaced)
    # Re-express both jaws in the legacy world frame (evaluation only).
    world = l @ a0 @ np.linalg.inv(u)
    wn = ln @ l[:3, :3].T
    ref, _ = rf.refine(rf.apply(u, up), rf.apply(l, lp),
                       wn / np.linalg.norm(wn, axis=1, keepdims=True), world, **params)
    equivalent = rms(rf.apply(l @ pred, up), rf.apply(ref @ u, up))
    rng = np.random.default_rng([42, i])
    def frame():
        t = np.eye(4)
        t[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        t[:3, 3] = rng.uniform(-10, 10, 3)
        return t
    b, c = frame(), frame()
    other, _ = predict(rf.apply(b, up), rf.apply(c, lp), ln @ c[:3, :3].T,
                       c @ a0 @ np.linalg.inv(b))
    equiv = rms(rf.apply(c @ pred, up), rf.apply(other @ b, up))
    scale = np.diag([.02, .02, .02, 1])
    y, x = scale @ c, scale @ b
    back = rf.to_world(rf.to_pred(a0, y, x), y, x)
    trip = rms(rf.apply(a0, up), rf.apply(back, up))
    return dict(legacy_mm=equivalent, axes_mm=equiv, roundtrip_mm=trip, invariant=True,
                before=rms(rf.apply(a0, up), q), after=rms(rf.apply(pred, up), q),
                passed=bool(max(equivalent, equiv, trip) <= 1e-5))


def run(stage, tag, fn, n=8):
    out = ROOT / stage / tag
    out.mkdir(exist_ok=True, parents=True)
    files = inputs(n)
    sources = [Path(__file__), Path('refine/clinical/baseline.py'), Path(sys.modules[fn.__module__].__file__), Path('bitedata/refine.py'),
               Path('refine/apply_garf.py'), Path('bitedata/sampling.py'), Path('meditmesh/reader.py')]
    manifest = dict(inputs=[[digest(p) for p in pair] for pair in files],
                    code={str(p): digest(p) for p in sources}, split=digest(SPLIT_CSV),
                    sets=digest(DEFAULT_SETS_CSV), seed=17, n=n, setting=W07, levels=LEVELS)
    meta = out / 'manifest.json'
    if meta.exists():
        assert json.loads(meta.read_text()) == json.loads(json.dumps(manifest)), 'changed inputs'
    else:
        save(meta, manifest)
    print(datetime.now(), stage, tag, os.getpid(), digest(meta), flush=True)
    rows = []
    for i, pair in enumerate(files):
        target = out / f'{i:04}.json'
        if not target.exists():
            if (ROOT / 'STOP').exists():
                raise SystemExit(75)
            start = time.monotonic()
            row = fn(load(pair, i), i)
            row.update(seconds=time.monotonic()-start, rss_kib=resource.getrusage(0).ru_maxrss)
            save(target, row)
        rows.append(json.loads(target.read_text()))
        print(datetime.now(), stage, i+1, '/', n, flush=True)
    if not all(r.get('passed', True) for r in rows):
        raise RuntimeError('audit tolerance exceeded')
    save(out / 'done.json', dict(n=n, finished=str(datetime.now()), manifest=digest(meta)))
    return rows


def lock():
    handle = (ROOT / 'worker.lock').open('a')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


if __name__ == '__main__':
    with lock():
        rows = run('E001', 'audit1', check)
        print({k: max(r[k] for r in rows) for k in rows[0]})
