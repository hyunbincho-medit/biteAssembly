"""Fixed train perturbations. Separate the T-007 control from GT-based diagnostics."""
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from bitedata.refine import apply
from .baseline import predict
from .pilot import ROOT, digest, lock, perturb, rms, run, save
from .surface import Measure


def starts(i, expanded):
    if not expanded:
        yield 'zero', 0, 'none', np.zeros(3), np.zeros(3)
    rng = np.random.default_rng([71 if expanded else 17, i])
    pair = rng.normal(size=(2, 3))
    pair /= np.linalg.norm(pair, axis=1, keepdims=True)
    directions = [('s71' if expanded else 's17', *pair)]
    if expanded:
        for label, axis in zip('xyz', np.eye(3)):
            for sign, v in [('+', axis), ('-', -axis)]:
                directions.append((sign+label, v, v))
    for label, t, axis in directions:
        for level in range(1, 8):
            for mode in ('t', 'r', 'both'):
                yield label, level, mode, t, axis


def compare(measure, pose, gt_mask):
    stats, mask, _ = measure.evaluate(pose)
    stats.update(lost=int((gt_mask & ~mask).sum()), added=int((mask & ~gt_mask).sum()),
                 retained=int((mask & gt_mask).sum()))
    return stats


def evaluate(data, i, expanded=False):
    _, (up, low), (_, normals), (u, l) = data
    gt = np.linalg.inv(l) @ u
    truth = apply(gt, up)
    center = truth.mean(0)
    trials = []
    for label, level, mode, t, axis in starts(i, expanded):
        if (ROOT / 'STOP').exists():
            raise SystemExit(75)
        initial = perturb(center, level, mode, t, axis) @ gt
        begin = time.monotonic()
        pred, info = predict(up, low, normals, initial)
        elapsed = time.monotonic() - begin
        before = rms(apply(initial, up), truth)
        after = rms(apply(pred, up), truth)
        trials.append(dict(label=label, level=level, mode=mode, before=before, after=after,
                           delta=after-before, shift=np.linalg.norm(apply(pred, up).mean(0)-center),
                           rot_deg=np.rad2deg(Rotation.from_matrix(pred[:3, :3] @ gt[:3, :3].T).magnitude()),
                           seconds=elapsed, initial=initial.tolist(), final=pred.tolist(), info=info))
    m = Measure(data, i)
    truth_stats, mask, _ = m.evaluate(gt)
    worst = max(trials, key=lambda r: r['delta'])
    for r in trials:
        if r is worst or r['level'] == 0:
            for key in ['initial', 'final']:
                r[key+'_surface'] = compare(m, np.array(r[key]), mask)
    return dict(trials=trials, gt=truth_stats, worst_delta=worst['delta'])


def axes(data, i):
    return evaluate(data, i, True)


def queue():
    parent = ROOT / 'E004'
    for stage in ['E001/audit1', 'E003/surface1']:
        d = ROOT / stage
        assert (d / 'exit').read_text().strip() == '0'
        assert json.loads((d/'done.json').read_text())['manifest'] == digest(d/'manifest.json')
    for tag, fn in [('random1', evaluate), ('directions1', axes)]:
        if (ROOT/'STOP').exists():
            raise SystemExit(75)
        if os.getloadavg()[0] > 8:
            raise SystemExit(76)
        status = dict(stage=tag, pid=os.getpid(), started=str(datetime.now()),
                      surface=digest(Path(__file__).with_name('surface.py')))
        save(parent / 'queue.json', status)
        run('E004', tag, fn)
    save(parent / 'queue.json', dict(stage='complete', finished=str(datetime.now())))


if __name__ == '__main__':
    with lock():
        queue()
