"""Reproduce E036 angle arithmetic and diagnose the distance to other solutions."""
from collections import Counter
from unittest.mock import patch
import numpy as np
from . import neighbor_t017 as method
from . import test_neighbor_t017 as probe
from .test_rank_noise_t017 import guard


def check(period,extra):
    counts = Counter()
    err = []
    old_angles = np.deg2rad
    def angles(degrees):
        if not extra and np.shape(degrees)==(12,):
            assert np.allclose(old_angles(degrees),(np.arange(12)+.25)*np.pi/6)
            return (np.arange(12)+.25)*np.pi/6
        return old_angles(degrees)
    with patch.object(probe.np,'deg2rad',side_effect=angles):
        jobs = list(probe.cases(period,extra))
    for job in jobs:
        guard()
        mesh,_,_,_,anchor,current = job
        trials = []
        predict = method.predict
        def collect(*args):
            pose,info = predict(*args)
            if 'reason' not in info:
                trials.append(pose)
            return pose,info
        with patch.object(method,'predict',side_effect=collect):
            result,info = method.propose(*job,guard)
        a,b,c = [method.displacement(mesh.up,x,np.eye(4)) for x in (anchor,current,result)]
        err.append((b,c))
        counts['replaced'] += info['action']=='neighbor'
        if b>=a+1:
            counts['ge1'] += 1
            counts['error_gt5'] += b>5
            counts['error_gt7'] += b>7
            counts['candidate_le5'] += any(method.displacement(mesh.up,p,np.eye(4))<=5 for p in trials)
            counts['candidate_le1'] += any(method.displacement(mesh.up,p,np.eye(4))<=1 for p in trials)
            old = mesh.evaluate(current)[0]
            # Identity is a diagnostic oracle only.
            new,mask,_ = mesh.evaluate(np.eye(4))
            counts['oracle_support'] += method.improves(old,new,mask.sum(),method.support(mesh,current),
                                                        method.support(mesh,np.eye(4)))
    print(period,len(err),np.mean(err,axis=0),dict(counts),flush=True)


if __name__=='__main__':
    for p in (4.,5.,3.5):
        check(p,p==3.5)
