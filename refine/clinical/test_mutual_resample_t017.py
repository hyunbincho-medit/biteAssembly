"""Challenge nonuniform matches by independently sampling the same synthetic grid."""
from collections import Counter
from unittest.mock import patch
import numpy as np
from . import test_mutual_t017 as probe
from . import mutual_t017 as model
from .test_mutual_agree_t017 import confirm


def run(period,reverse):
    probe.guard()
    m,v,n = probe.flat(period)
    rng = np.random.default_rng(3802)
    sizes = (125,640) if reverse else (640,125)
    keep = np.concatenate([rng.choice(np.flatnonzero(mask),count,replace=False)
                           for mask,count in zip((v[:,0]<0,v[:,0]>=0),sizes)])
    check = np.random.default_rng(3803).choice(len(v),765,replace=False)
    counts = Counter()
    with patch.object(probe,'flat',return_value=(m,v[keep],n[keep])):
        for job in probe.cases(period,Counter()):
            counts['active'] += 1
            first = model.propose(*job,probe.guard)
            if first[1]['action']!='ranked':
                continue
            counts['ranked'] += 1
            other = model.propose(m,v[check],n[check],*job[-2:],probe.guard)
            p = confirm(m.up,job[-1],first,other)
            old,x,z = [model.displacement(m.up,q,np.eye(4)) for q in (job[-1],first[0],p)]
            counts['kept'] += int(p is first[0])
            counts['rescues_kept'] += int(old>5>=z)
            counts['rescues_lost'] += int(old>5>=x and z>5)
            counts['ge05_prevented'] += int(x>=old+.5 and z<old+.5)
            counts['ge05_remaining'] += int(z>=old+.5)
            counts['new_prevented'] += int(old<=5<x and z<=5)
            counts['new_remaining'] += int(old<=5<z)
    print(period,sizes,dict(counts),flush=True)


if __name__=='__main__':
    for flip in (False,True):
        for p in (3.5,4.5,5.5):
            run(p,flip)
