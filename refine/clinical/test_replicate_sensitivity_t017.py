"""Paired E041 sampling and coordinate-noise stress test, unchanged decisions."""
from hashlib import sha256
import json
import numpy as np
from .test_replicate_surface_t017 import geometry, panels, accepted, guard
from .replicate_t017 import challenge, sample
from .stable_face_t017 import StableFace
from .surface import Surface, topology
from bitedata.refine import apply

OUT = panels.OUT/'sensitivity1'


def run():
    guard()
    OUT.mkdir()
    for tag,period,flip,generate in [('noise1',3.25,False,panels.second.jobs),
                                     ('tilt1',4.2,True,panels.jobs)]:
        name = f'{tag}-{int(flip)}-{period}'
        d = OUT/name
        d.mkdir()
        votes = []
        for i,(job,p,action) in enumerate(generate(period,flip)):
            path = panels.OUT/'surface1'/name/f'{i:02}.json'
            ref = json.loads(path.read_text())
            assert action==ref['action']
            if action!='ranked':
                continue
            m,_,_,_,prior = job
            high,low = geometry(m)
            tri,_,good,_ = topology(*high)
            surface = StableFace(Surface(*low))
            pair = []
            for seed in range(4105,4109):
                guard()
                x,u = sample(tri,good,[seed,500+i],8192)
                near = np.minimum(*(surface.closest(apply(q,x))[0] for q in (prior,p)))<=2
                j = np.flatnonzero(near)[:2048]
                x,u = x[j],u[j]
                noise = np.random.default_rng(4003).normal(0,.03,x.shape)
                row = [challenge(a,u,surface,p,prior,guard) for a in (x,x+noise)]
                if seed==4105:
                    assert all(ref[k]==v for k,v in row[0].items())
                pair.append([accepted(v) for v in row])
                panels.write(d/f'{i:02}-{seed}.json',row)
            votes.append(pair)
        arr = np.array(votes)
        print(tag,len(arr),'kept by seed',arr.sum(0).tolist(),'switches',
              int((arr[:,:,0]!=arr[:,:,1]).sum()),'unanimous',arr.all(1).sum(0).tolist(),flush=True)
    files = sorted(OUT.glob('*/*.json'))
    assert len(files)==28
    panels.write(OUT/'done.json',dict(n=len(files),sha256=sha256(b''.join(f.read_bytes() for f in files)).hexdigest()))


if __name__=='__main__':
    run()
