"""E037 synthetic tilted surfaces. Identity used only to score finished poses."""
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from .test_rank_noise_t017 import guard, ridges, eligible, original
from .neighbor_t017 import propose, displacement, improves


def cases(period, extra):
    guard()
    mesh,low,ln = ridges(period,True)
    mesh.area = 140.
    seed,sigma,axis,tilt,offset = (3701,.08,'y',-4,17) if extra else (3601,.05,'x',3,7.5)
    mesh.up += np.random.default_rng(seed).normal(0.,sigma,mesh.up.shape)
    for radius in (3.5,4.5,5.5):
        for a in np.deg2rad(np.arange(12)*30+offset):
            guard()
            anchor = np.eye(4)
            anchor[:3,:3] = Rotation.from_euler(axis,tilt,degrees=True).as_matrix()
            anchor[:3,3] = [radius*np.cos(a),radius*np.sin(a),1.45]
            start = anchor.copy()
            start[2,3] = -1.65
            if not eligible(mesh.evaluate(start)[0],mesh.evaluate(anchor)[0]):
                continue
            current,_ = original(mesh,low,ln,start,anchor)
            if np.array_equal(anchor,current):
                continue
            yield mesh,low,ln,start,anchor,current


def run(period,extra):
    counts = Counter()
    rows = []
    for job in cases(period,extra):
        pose,info = propose(*job,guard)
        counts[info['action']] += 1
        if info['action']!='neighbor':
            assert np.array_equal(pose,job[-1])
        rows.append([displacement(job[0].up,p,np.eye(4)) for p in (*job[-2:],pose)])
    if not rows:
        print(period,'none')
        return
    a,b,c = np.array(rows).T
    if not extra:
        assert (len(rows),sum(b>=a+1))==((29,6) if period==4 else (26,0))
    print(period,len(rows),dict(counts),'mean',round(b.mean(),6),round(c.mean(),6),
          'ge1 vs anchor',sum(b>=a+1),sum(c>=a+1),'better/worse',sum(c<b),sum(c>b),
          'rescue/new',sum((b>5)&(c<=5)),sum((c>5)&(b<=5)),
          'still>5',sum(c>5),'lost rescues',sum((a>5)&(b<=5)&(c>5)),flush=True)


if __name__=='__main__':
    for period in (4.,5.,3.5,4.5,5.5):
        run(period,period%1!=0)
