"""Frozen noisy tilt probe. All synthetic poses have the identity as reference."""
from collections import Counter, defaultdict
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation
from .test_ridges_t017 import ridges, original, eligible, propose as interleave
from .normal_rank_t017 import propose, displacement


def guard():
    root = Path('refine/runs/T-017')
    if time.time()>=1798416000 or any((root/name).exists() for name in ('STOP','host/STOP')):
        raise SystemExit(75)


def run(period):
    guard()
    m,v,n = ridges(period,True)
    m.area = 140.
    m.up += np.random.default_rng(3601).normal(0.,.05,m.up.shape)
    counts = Counter()
    groups = defaultdict(list)
    for radius in (3.5,4.5,5.5):
        for a in (np.arange(12)+.25)*np.pi/6:
            guard()
            prior = np.eye(4)
            prior[:3,:3] = Rotation.from_euler('x',3,degrees=True).as_matrix()
            prior[:3,3] = [radius*np.cos(a),radius*np.sin(a),1.45]
            start = prior.copy()
            start[2,3] = -1.65
            if not eligible(m.evaluate(start)[0],m.evaluate(prior)[0]):
                counts['outside'] += 1
                continue
            p,_ = original(m,v,n,start,prior)
            old = displacement(m.up,prior,np.eye(4))
            if not np.array_equal(p,prior):
                counts['E019'] += 1
                groups['E019'].append((old,displacement(m.up,p,np.eye(4))))
                continue
            counts['entered'] += 1
            for label,fn in [('E035',interleave),('E036',propose)]:
                q,info = fn(m,v,n,start,prior,guard)
                counts[label+'_'+info['action']] += 1
                if info['action'] not in ('interleave','ranked'):
                    assert np.array_equal(q,prior)
                groups[label].append((old,displacement(m.up,q,np.eye(4))))
    assert counts['outside']+counts['E019']+counts['entered']==36
    print('period',period,dict(counts),flush=True)
    for label,pairs in groups.items():
        a,b = np.array(pairs).T
        print(label,len(a),'mean',a.mean(),b.mean(),'worse',sum(b>a+1e-8),
              'ge1',sum(b>=a+1),'rescued',sum((a>5)&(b<=5)),'new',sum((a<=5)&(b>5)),flush=True)


if __name__=='__main__':
    for period in (4.,5.):
        run(period)
