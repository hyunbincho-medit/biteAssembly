"""Frozen paired synthetic E038/E040/E041 replays and third panel."""
from collections import Counter
from hashlib import sha256
import json
import numpy as np
from scipy.spatial.transform import Rotation
from . import test_area_vote_t017 as first, test_prior_noise_t017 as second
from .test_area_vote_t017 import guard, probe, model, patch_sample, write, summarize
from .replicate_t017 import challenge

OUT = first.ROOT.parent/'E041'


def jobs(period,flip):
    guard()
    m,v,n = probe.flat(period)
    m.up += np.random.default_rng(4102).normal(0,.02,m.up.shape)
    rng = np.random.default_rng(4101)
    sizes = (265,500) if flip else (500,265)
    keep = np.concatenate([rng.choice(np.flatnonzero(mask),count,replace=False)
                           for mask,count in zip((v[:,0]<0,v[:,0]>=0),sizes)])
    for radius in (3.5,4.5,5.5):
        for theta in (np.arange(12)+.25)*np.pi/6:
            guard()
            a = np.eye(4)
            a[:3,:3] = Rotation.from_euler('y',-1.5,degrees=True).as_matrix()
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


def new_sample(m):
    x,u = patch_sample(m,4104)
    return x+np.random.default_rng(4103).normal(0,.02,x.shape),u


def evaluate(root,periods,generate,draw,previous=None):
    guard()
    root.mkdir()
    for flip in (False,True):
        for period in periods:
            sub = root/f'{int(flip)}-{period}'
            sub.mkdir()
            rows = []
            for i,(job,p,action) in enumerate(generate(period,flip)):
                row = dict(action=action)
                m,_,_,_,prior = job
                if action=='ranked':
                    verdict = challenge(*draw(m),m.lower,p,prior,guard)
                    old,new = [model.displacement(m.up,q,np.eye(4)) for q in (prior,p)]
                    row.update(**verdict,old=old,new=new,raw=True)
                if previous:
                    ref = json.loads((previous/sub.name/f'{i:02}.json').read_text())
                    assert action==ref['action']
                    if action=='ranked':
                        assert row['margin']==ref['keep']
                        assert all(row[k]==ref[k] for k in ref if k not in ('reason','keep'))
                write(sub/f'{i:02}.json',row)
                rows.append(row)
            assert len(rows)==36
            print(root.name,sub.name,Counter(r['reason'] for r in rows if 'reason' in r),
                  *(summarize(rows,key) for key in ('raw','margin','keep')),flush=True)
    files = sorted(root.glob('*/*.json'))
    assert len(files)==72*len(periods)
    write(root/'done.json',dict(n=len(files),sha256=sha256(b''.join(f.read_bytes() for f in files)).hexdigest()))


if __name__=='__main__':
    guard()
    OUT.mkdir()
    evaluate(OUT/'synthetic1',(3.5,4.5,5.5),first.jobs,patch_sample,second.PANEL1)
    evaluate(OUT/'noise1',(3.25,3.75,4.75,5.25),second.jobs,second.noisy_sample,second.OUT)
    evaluate(OUT/'tilt1',(3.4,4.2,5.1),jobs,new_sample)
