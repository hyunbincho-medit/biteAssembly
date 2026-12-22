"""Predefined oblique synthetic stress panel for E043."""
import numpy as np
from scipy.spatial.transform import Rotation
from .test_phase_t017 import OUT as PREV, inputs, panels, seal, guard
from .veto_t017 import decide

OUT = PREV.parent.parent/'E043'/'fresh1'
PERIODS = (3.1,3.3,3.6,3.9,4.3,4.7)


def jobs(period,flip):
    guard()
    m,v,n = panels.probe.flat(period)
    m.up += np.random.default_rng(4301).normal(0,.025,m.up.shape)
    rng = np.random.default_rng(4302)
    counts = (150,600) if flip else (600,150)
    ids = np.concatenate([rng.choice(np.flatnonzero(mask),count,replace=False)
                          for mask,count in zip((v[:,0]<0,v[:,0]>=0),counts)])
    for radius in (3.5,4.5,5.5):
        for angle in (np.arange(12)+.375)*np.pi/6:
            guard()
            a = np.eye(4)
            a[:3,:3] = Rotation.from_euler('xy',[1.2,-1.2],degrees=True).as_matrix()
            a[:3,3] = [radius*np.cos(angle),radius*np.sin(angle),-.9]
            b = a.copy()
            b[2,3] = 1.
            job = m,v[ids],n[ids],a,b
            orig,info = panels.probe.moderate_t017.propose(*job,guard)
            if info['action'] in ('moderate','unchanged'):
                yield m,b,None,'outside'
                continue
            assert np.array_equal(orig,b)
            p,decision = panels.model.propose(*job,guard)
            yield m,b,p,decision['action']


def run():
    guard()
    OUT.mkdir(parents=True)
    rows = []
    for period in PERIODS:
        for flip in (False,True):
            d = OUT/f'{period}-{int(flip)}'
            d.mkdir()
            for i,(m,b,p,action) in enumerate(jobs(period,flip)):
                row = dict(action=action)
                if action=='ranked':
                    row.update(decide(*inputs(m,b,p,i)))
                    row['old'],row['new'] = [panels.model.displacement(m.up,t,np.eye(4)) for t in (b,p)]
                    rows.append(row)
                panels.write(d/f'{i:02}.json',row)
        print(period,len(rows),*(panels.summarize(rows,k) for k in ('base','both','veto')))
    meta = seal(OUT)
    assert meta['n']==432
    panels.write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    run()
