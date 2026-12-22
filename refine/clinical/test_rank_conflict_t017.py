"""Synthetic E019 failure attribution. Reconstruct viable alternatives without GT."""
from collections import Counter
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from . import baseline
from .tangent_t017 import safe
from .normal_rank_t017 import displacement, rotation_angle, select
from .test_rank_noise_t017 import guard, ridges, eligible, original


def replay(m,v,n,start,prior):
    old = m.evaluate(prior)[0]
    options = []
    predict = baseline.predict

    def collect(*args):
        p,info = predict(*args)
        if 'reason' not in info and rotation_angle(start,p)<=12:
            motion = displacement(m.up,p,start)
            if motion<=8:
                stat,mask,_ = m.evaluate(p)
                area = stat['contact_mm2']
                if area>=100 and safe(old,stat,int(mask.sum())):
                    options.append(((area,stat['valid'],-motion),p))
        return p,info

    with patch.object(baseline,'predict',side_effect=collect):
        p,_ = original(m,v,n,start,prior)
    if np.array_equal(p,prior):
        return None
    _,decision = select(m.up,prior,options)
    assert np.array_equal(p,options[0][1])
    group = 'single' if len(options)==1 else 'conflict' if decision=='conflict' else 'multi'
    return group,p,options


def run(period):
    guard()
    m,v,n = ridges(period,True)
    m.area = 140.
    m.up += np.random.default_rng(3601).normal(0.,.05,m.up.shape)
    stats = Counter()
    for r in (3.5,4.5,5.5):
        for a in (np.arange(12)+.25)*np.pi/6:
            guard()
            prior = np.eye(4)
            prior[:3,:3] = Rotation.from_euler('x',3,degrees=True).as_matrix()
            prior[:3,3] = [r*np.cos(a),r*np.sin(a),1.45]
            start = prior.copy()
            start[2,3] = -1.65
            if not eligible(m.evaluate(start)[0],m.evaluate(prior)[0]):
                continue
            record = replay(m,v,n,start,prior)
            if record is None:
                continue
            group,p,options = record
            # Ground truth is used only to diagnose failed selections here.
            old,new = [displacement(m.up,q,np.eye(4)) for q in (prior,p)]
            stats[group,'n'] += 1
            stats[group,'rescued'] += int(new<=5<old)
            stats[group,'new'] += int(old<=5<new)
            if new>old+1e-8:
                stats[group,'worse'] += 1
                stats[group,'improving_alternative'] += int(any(
                    displacement(m.up,q,np.eye(4))<old for _,q in options[1:]))
    for key,expected in zip(('n','worse','rescued','new'),(29,6,1,1) if period==4 else (26,0,2,0)):
        assert sum(count for (_,k),count in stats.items() if k==key)==expected
    print(period,dict(stats),flush=True)


if __name__=='__main__':
    for period in (4.,5.):
        run(period)
