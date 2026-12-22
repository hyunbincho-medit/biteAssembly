"""Offline paired E042 replay. Synthetic inputs only, independent of scan loader."""
from hashlib import sha256
import json
import numpy as np
from bitedata.refine import apply
from . import test_replicate_t017 as panels
from .check_replicate_t017 import guard, accepted
from .phase_t017 import challenge, StableFace
from .replicate_t017 import sample
from .surface import Surface, topology

SOURCE = panels.OUT/'surface1'
OUT = SOURCE.parent.parent/'E042'/'phase1'
REFERENCE = 'd47e548490b23184d99831c31070c4b21028be27978c95cb8a77d6b44ec244ee'


def seal(root):
    guard()
    files = sorted(root.glob('*/*.json'))
    return dict(n=len(files),sha256=sha256(b''.join(p.read_bytes() for p in files)).hexdigest())


def inputs(m,prior,p,i):
    # Rebuild the surface1 two-layer upper fixture with identical face ordering.
    tri = m.lower.tri
    low,f = np.unique(tri.reshape(-1,3),axis=0,return_inverse=True)
    f = f.reshape(-1,3)
    x,y,_ = tri.mean(1).T
    g = f[(abs(x)<=14)&(abs(y)<=5),::-1]
    v = low+[0.,0.,.1]
    tri,_,good,_ = topology(np.vstack((v,v+[0.,0.,7.])),np.vstack((g,g+len(v))))
    lower = StableFace(Surface(low,f))
    points,u = sample(tri,good,[4105,500+i],8192)
    d = [lower.closest(apply(q,points))[0] for q in (prior,p)]
    j = np.flatnonzero(np.minimum(*d)<=2)[:2048]
    return points[j],u[j],lower,p,prior,guard


def cases():
    assert seal(SOURCE)==dict(n=360,sha256=REFERENCE)
    generators = dict(synthetic1=panels.first.jobs,noise1=panels.second.jobs,tilt1=panels.jobs)
    for d in sorted(p for p in SOURCE.iterdir() if p.is_dir()):
        tag,flip,period = d.name.split('-')
        for i,(job,p,action) in enumerate(generators[tag](float(period),bool(int(flip)))):
            guard()
            path = d/f'{i:02}.json'
            ref = json.loads(path.read_text())
            assert action==ref['action']
            if action=='ranked':
                m,_,_,_,prior = job
                assert [panels.model.displacement(m.up,q,np.eye(4)) for q in (prior,p)]==[ref['old'],ref['new']]
                yield path.relative_to(SOURCE),ref,inputs(m,prior,p,i)


def run():
    guard()
    OUT.mkdir(parents=True)
    rows = []
    for path,ref,args in cases():
        a,b = [challenge(*args,degrees=t) for t in (0,15)]
        assert len(args[0])==ref['n']
        assert all(v==ref[k] for k,v in a.items() if k!='trials')
        row = dict(old=ref['old'],new=ref['new'],base=accepted(a),shift=accepted(b),
                   votes=[a,b],action='ranked',both=a['keep'] and b['keep'])
        (OUT/path.parent).mkdir(exist_ok=True)
        panels.write(OUT/path,row)
        rows.append(row)
        if len(rows)%5==0:
            print(len(rows),*(panels.summarize(rows,k) for k in ('base','shift','both')))
    meta = seal(OUT)
    assert len(rows)==meta['n']==35
    panels.write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    run()
