"""E077. Isolate nearest face tie changes by replacing only the lower search."""
from copy import copy
import numpy as np
from bitedata.refine import apply
from .relieve_t017 import StableFace
from .test_contact_relief_t017 import (OUT as SOURCE, guard, read, seal, write, cases,
                                       predict, reframe, displacement)
OUT = SOURCE.parent.parent/'E077'/'ties1'


def stable(job):
    mesh = copy(job[0])
    mesh.lower = StableFace(mesh.lower)
    return (mesh,*job[1:])


def support(job):
    m, q = job[:2]
    mask = m.evaluate(q)[1]
    d, j = m.lower.closest(apply(q,m.up))
    return mask,d,j


def compare(a,b,u,l):
    n, p = predict(a)
    m, q = predict(b)
    assert n==m and p.keys()==q.keys()
    errors = {k:displacement(a[0].up,v,np.linalg.inv(l)@q[k]@u) for k,v in p.items()}
    x,d,i = support(a)
    y,e,j = support(b)
    diff = (x|y)&(i!=j)
    return dict(errors=errors, flipped=int((x!=y).sum()), changed=int(diff.sum()),
                max_distance_delta=float(np.max(abs(d[diff]-e[diff]),initial=0.)))


def run():
    guard()
    assert seal(SOURCE)==read(SOURCE/'done.json')==dict(n=48,sha256='99c263b7f3ee485ba7055a63413e93f9c6c864f6b62c7668dc4e6d55fb5f2a93')
    OUT.mkdir(parents=True)
    for j,(k,i,h,job,_) in enumerate(cases(),1):
        guard()
        key = f'{k}/{i}-{h}.json'
        alt,u,l = reframe(job,7601+j)
        before = compare(job,alt,u,l)
        assert max(before['errors'].values(),default=0.)==read(SOURCE/key)['error']
        after = compare(stable(job),stable(alt),u,l)
        (OUT/str(k)).mkdir(exist_ok=True)
        write(OUT/key,dict(before=before,after=after))
    meta = seal(OUT)
    assert meta['n']==48
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
