"""E039 frozen synthetic comparison. Save only statistics, one file per pose."""
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
import numpy as np
from . import test_mutual_t017 as probe, mutual_t017 as model
from .area_vote_t017 import sample, challenge

ROOT = Path('refine/runs/T-017/E039')
OUT = ROOT/'synthetic1'
guard = probe.guard


def patch_sample(m, seed=3901):
    tri = m.lower.tri
    x, y, _ = tri.mean(1).T
    central = (abs(x)<=14) & (abs(y)<=5)
    return sample(tri[central, ::-1]+[0., 0., .1], m.lower.good[central], seed)


def jobs(period, flip):
    guard()
    m, v, n = probe.flat(period)
    rng = np.random.default_rng(3802)
    sizes = (125,640) if flip else (640,125)
    keep = np.concatenate([rng.choice(np.flatnonzero(mask),count,replace=False)
                           for mask,count in zip((v[:,0]<0,v[:,0]>=0),sizes)])
    for radius in (3.5,4.5,5.5):
        for theta in (np.arange(12)+.25)*np.pi/6:
            guard()
            a,b = np.eye(4),np.eye(4)
            a[:3,3] = [radius*np.cos(theta),radius*np.sin(theta),-.9]
            b[:3,3] = [*a[:2,3],1.]
            job = m,v[keep],n[keep],a,b
            orig,info = probe.moderate_t017.propose(*job,guard)
            if info['action'] in ('moderate','unchanged'):
                yield job,None,'outside'
                continue
            assert np.array_equal(orig,b)
            p,decision = model.propose(*job,guard)
            yield job,p,decision['action']


def write(path, item):
    guard()
    with path.open('x') as f:
        json.dump(item, f, sort_keys=True, allow_nan=False)


def summarize(rows, key):
    c = Counter()
    for row in rows:
        if row['action']!='ranked':
            continue
        a,b = row['old'], row['new']
        keep = row[key]
        c['accepted'] += int(keep)
        c['rescued'] += int(keep and a>5>=b)
        c['worse'] += int(keep and b>a)
        c['ge05'] += int(keep and b>=a+.5)
        c['new5'] += int(keep and a<=5<b)
    return list(c.values())


def run():
    guard()
    OUT.mkdir(parents=True)
    for flip in (False,True):
        for period in (3.5,4.5,5.5):
            sub = OUT/f'{int(flip)}-{period}'
            sub.mkdir()
            rows = []
            for i,(job,p,action) in enumerate(jobs(period,flip)):
                row = dict(action=action)
                m,_,_,_,prior = job
                if action=='ranked':
                    verdict = challenge(*patch_sample(m), m.lower, p, guard)
                    old,new = [model.displacement(m.up,q,np.eye(4)) for q in (prior,p)]
                    row.update(**verdict, old=old, new=new, raw=True)
                write(sub/f'{i:02}.json',row)
                rows.append(row)
            assert len(rows)==36
            print(sub.name, sum(r['action']!='outside' for r in rows),
                  *(summarize(rows,key) for key in ('raw','safe','keep')), flush=True)
    files = sorted(OUT.glob('*/*.json'))
    assert len(files)==216
    write(OUT/'done.json',dict(n=len(files),sha256=sha256(b''.join(f.read_bytes() for f in files)).hexdigest()))


if __name__=='__main__':
    run()
