"""E040 second synthetic panel, fixed before evaluation."""
from collections import Counter
from hashlib import sha256
import numpy as np
from scipy.spatial.transform import Rotation
from .test_area_vote_t017 import guard, probe, patch_sample, model, write, summarize
from .test_prior_vote_t017 import OUT as PANEL1
from .prior_vote_t017 import challenge

OUT = PANEL1.parent/'noise1'


def jobs(period,flip):
    guard()
    m,v,n = probe.flat(period)
    m.up += np.random.default_rng(4002).normal(0,.03,m.up.shape)
    rng = np.random.default_rng(4001)
    sizes = (125,640) if flip else (640,125)
    keep = np.concatenate([rng.choice(np.flatnonzero(mask),count,replace=False)
                           for mask,count in zip((v[:,0]<0,v[:,0]>=0),sizes)])
    for radius in (3.5,4.5,5.5):
        for theta in (np.arange(12)+.25)*np.pi/6:
            guard()
            a = np.eye(4)
            a[:3,:3] = Rotation.from_euler('x',2,degrees=True).as_matrix()
            a[:3,3] = [radius*np.cos(theta),radius*np.sin(theta),-.9]
            b = a.copy()
            b[2,3] = 1.
            job = m,v[keep],n[keep],a,b
            orig,info = probe.moderate_t017.propose(*job,guard)
            if info['action'] in ('moderate','unchanged'):
                yield job,None,'outside'
                continue
            assert np.array_equal(orig,b)
            p,decision = model.propose(*job,guard)
            yield job,p,decision['action']


def noisy_sample(m):
    x,u = patch_sample(m,4004)
    return x+np.random.default_rng(4003).normal(0,.03,x.shape),u


def run():
    guard()
    OUT.mkdir(parents=True)
    for flip in (False,True):
        for period in (3.25,3.75,4.75,5.25):
            sub = OUT/f'{int(flip)}-{period}'
            sub.mkdir()
            rows = []
            for i,(job,p,action) in enumerate(jobs(period,flip)):
                row = dict(action=action)
                m,_,_,_,prior = job
                if action=='ranked':
                    verdict = challenge(*noisy_sample(m),m.lower,p,prior,guard)
                    old,new = [model.displacement(m.up,q,np.eye(4)) for q in (prior,p)]
                    row.update(**verdict,old=old,new=new,raw=True)
                write(sub/f'{i:02}.json',row)
                rows.append(row)
            assert len(rows)==36
            print(sub.name,sum(r['action']!='outside' for r in rows),
                  Counter(r['reason'] for r in rows if 'reason' in r),
                  *(summarize(rows,key) for key in ('raw','keep')),flush=True)
    files = sorted(OUT.glob('*/*.json'))
    assert len(files)==288
    write(OUT/'done.json',dict(n=len(files),sha256=sha256(b''.join(f.read_bytes() for f in files)).hexdigest()))


if __name__=='__main__':
    run()
