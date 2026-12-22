"""Post hoc synthetic E038 diagnostic. The primary E038 decision stays frozen."""
from collections import Counter
from unittest.mock import patch
import numpy as np
from . import test_mutual_t017 as probe
from . import mutual_t017 as algorithm


def confirm(up,prior,left,right):
    a,b = left[0],right[0]
    if left[1]['action']==right[1]['action']=='ranked' and algorithm.displacement(up,a,b)<=.5:
        return a
    return prior


def run(period,reverse):
    probe.guard()
    m,v,n = probe.flat(period)
    rng = np.random.default_rng(3802)
    sizes = (125,640) if reverse else (640,125)
    keep = np.concatenate([rng.choice(np.flatnonzero(mask),count,replace=False)
                           for mask,count in zip((v[:,0]<0,v[:,0]>=0),sizes)])
    stats = Counter()
    with patch.object(probe,'flat',return_value=(m,v[keep],n[keep])):
        for job in probe.cases(period,Counter()):
            a,b = [algorithm.propose(*job,probe.guard,mutual=flag) for flag in (True,False)]
            prior = job[-1]
            p = confirm(m.up,prior,a,b)
            old,x,y,z = [algorithm.displacement(m.up,q,np.eye(4)) for q in (prior,a[0],b[0],p)]
            stats['active'] += 1
            stats['agreed'] += int(p is a[0] and p is not prior)
            stats['mutual_ge05'] += int(x>=old+.5)
            stats['one_way_ge05'] += int(y>=old+.5)
            stats['blocked_ge05'] += int(x>=old+.5 and z<old+.5)
            stats['remaining_ge05'] += int(z>=old+.5)
            stats['rescued'] += int(old>5>=z)
            stats['one_way_rescues_lost'] += int(old>5>=y and z>5)
            stats['new'] += int(old<=5<z)
    print(period,sizes,dict(stats),flush=True)


if __name__=='__main__':
    for flip in (False,True):
        for p in (3.5,4.5,5.5):
            run(p,flip)
