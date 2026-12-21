"""Paired train-only ablation on fixed predictions, with case-level bootstrap."""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from bitedata.refine import apply
from .guard import decide
from .pilot import ROOT, digest, inputs, load, perturb, rms, save
from .stress import starts
from .verify import read


def paired(before, after):
    # Fixed-magnitude perturbations exactly at thresholds must not drift across them.
    a, b = np.round(before, 10), np.round(after, 10)
    change = np.round(b-a, 10)
    def score(x):
        return dict(median=np.median(x), mean=x.mean(), p90_95_99=np.percentile(x,[90,95,99]).tolist(),
                    over5=int((x>5).sum()), under1=int((x<1).sum()), under2=int((x<2).sum()))
    rng = np.random.default_rng(17)
    idx = rng.integers(0,len(a),size=(2000,len(a)))
    def ci(fn):
        diff = fn(b[idx],axis=(1,2)) - fn(a[idx],axis=(1,2))
        return np.percentile(diff,[2.5,97.5]).tolist()
    return dict(n=a.size, before=score(a), after=score(b),
                better=int((change<0).sum()), worse=int((change>0).sum()),
                ge05=int((change>=.5).sum()), ge1=int((change>=1).sum()),
                max_delta=change.max(), new5=int(((a<=5)&(b>5)).sum()),
                rescued5=int(((a>5)&(b<=5)).sum()), median_ci=ci(np.median),mean_ci=ci(np.mean))


def aggregate(cases):
    groups = {'perturbed':lambda r:r['level']>0}
    for level in sorted(set(r['level'] for r in cases[0])):
        groups[f'L{level}'] = lambda r, l=level:r['level']==l
    for mode in ('t','r','both'):
        groups[mode] = lambda r, m=mode:r['mode']==m
    results = {}
    for key, test in groups.items():
        grid = [[r for r in case if test(r)] for case in cases]
        a,b,keep = (np.array([[r[k] for r in g] for g in grid]) for k in ('before','after','keep'))
        guarded = np.where(keep,a,b)
        results[key] = dict(keep=int(keep.sum()), baseline=paired(a,b), guard=paired(a,guarded),
                            against_baseline=paired(b,guarded))
    return results


def main(tag):
    src = ROOT / 'E004' / {'guard1':'random1','guard2':'directions1'}[tag]
    out = src.parent / tag
    records = read(src)
    pairs = inputs(8)
    manifest = json.loads((src/'manifest.json').read_text())
    assert len(records)==len(pairs)==8
    assert [[digest(p) for p in pair] for pair in pairs] == manifest['inputs']
    config = dict(source=digest(src/'manifest.json'), stage=src.name,
                  data=[digest(src/f'{i:04}.json') for i in range(8)],
                  code={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('guard.py')]},
                  seed=17, bootstrap=2000, fixed_decimals=10)
    meta = out/'manifest.json'
    if meta.exists():
        assert json.loads(meta.read_text()) == config
    else:
        save(meta, config)
    print(datetime.now(), tag, os.getpid(), digest(meta),flush=True)
    cases = []
    for i, (record, pair) in enumerate(zip(records,pairs)):
        target = out/f'{i:04}.json'
        if not target.exists():
            if (ROOT/'STOP').exists():
                raise SystemExit(75)
            _, (up,low), (un,ln), (u,l) = load(pair,i)
            tree = cKDTree(low)
            gt = np.linalg.inv(l) @ u
            truth = apply(gt,up)
            trials = []
            for r, spec in zip(record['trials'],starts(i, tag=='guard2'), strict=True):
                if (ROOT/'STOP').exists():
                    raise SystemExit(75)
                label,level,mode,t,axis = spec
                assert (label,level,mode) == (r['label'],r['level'],r['mode'])
                pose = np.array(r['initial'])
                expected = perturb(truth.mean(0),level,mode,t,axis) @ gt
                np.testing.assert_allclose(pose, expected, atol=1e-10, rtol=0)
                start = time.monotonic()
                rule = decide(up,low,un,ln,pose,tree)
                elapsed = time.monotonic() - start
                before = rms(apply(pose,up),truth)
                after = rms(apply(np.array(r['final']),up),truth)
                assert max(abs(before-r['before']),abs(after-r['after'])) < 1e-9
                trials.append(dict(level=level,mode=mode,label=label,before=before,after=after,
                                   seconds=elapsed,**rule))
            save(target, dict(trials=trials))
        cases.append(json.loads(target.read_text())['trials'])
        print(datetime.now(),tag,i+1,'/ 8', flush=True)
    summary = aggregate(cases)
    save(out/'summary.json',summary)
    save(out/'done.json',dict(manifest=digest(meta),n=8,finished=str(datetime.now()),
                              rss_kib=resource.getrusage(0).ru_maxrss,
                              decision_median_sec=np.median([r['seconds'] for g in cases for r in g])))
    print(datetime.now(), tag, 'done', flush=True)


if __name__ == '__main__':
    tag = sys.argv[1]
    assert tag in ('guard1','guard2')
    with (ROOT/'E004'/'replay.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(tag)
