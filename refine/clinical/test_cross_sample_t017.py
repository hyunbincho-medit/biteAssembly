"""E081. Separate sampling in proposal generation from sampling in feasibility."""
from copy import copy
import numpy as np
from bitedata.sampling import sample_surface
from .surface import Measure
from .guarded_relief_t017 import (warnings, compare, StableFace, Surface, audit_vertex,
                                  screen, displacement, rigid)
from .test_guarded_relief_t017 import (OUT as OLD, guard, read, seal, write,
                                       cases, SHAPES, SITES, HEIGHTS)

ROOT = OLD.parent.parent
DENSE = ROOT/'E080/dense1'
OUT = ROOT/'E081/cross1'
NAMES = ('twist','contact')


def sampled(job, seed):
    upper,lower = job[2:4]
    x,n = sample_surface(*upper,8192,np.random.default_rng([17,seed]))
    return Measure(((upper,lower),(x.astype(float),None),(n.astype(float),None),None),seed)


def setup(m,q):
    obj = copy(m)
    obj.lower = StableFace(m.lower)
    _,c,v = obj.evaluate(q)
    return obj,c,v


def score(ctx,q,p):
    m,c,v = ctx
    assert rigid(p) and c.sum()>=18
    guard()
    stats,a,b = m.evaluate(p)
    return dict(drift=float(displacement(m.up,p,q)), retain=float((a&c).sum()/c.sum()),
                valid=float((b&v).sum()/v.sum()),forward=stats['depth_mm'])


def geometry(surf,up,low,p,hit):
    guard()
    return dict(apex=audit_vertex(surf,p,hit[0]),**screen(up,low,p,guard))


def trial(job,j):
    m,q,up,low = job[:4]
    hits = warnings(up,low,q,guard)
    if len(hits)!=1:
        assert len(hits)>1
        return {}
    surf = StableFace(Surface(*up))
    samples = [setup(m,q),setup(sampled(job,8000+j),q)]
    result = {}
    for label,ctx in zip(('old','dense'),samples):
        guard()
        options = compare(ctx[0],q,hits[0])
        result[label] = {key:dict(mesh=geometry(surf,up,low,options[key],hits[0]),
                                  gates=[score(x,q,options[key]) for x in samples]) for key in NAMES}
    return result


def run():
    guard()
    for d,n,h in [(OLD,112,'f80a8333fdc37d0d53962627dccd3394b165d15dbd5e8eb5eafed3ea3ef56bca'),
                  (DENSE,48,'3495287279936fc2992656ecd009d9e16fd166481fb478b7381532473b777a74')]:
        assert read(d/'done.json')==seal(d)==dict(n=n,sha256=h)
    OUT.mkdir(parents=True)
    for j,(k,i,h,job,_) in enumerate(cases(SHAPES,SITES,HEIGHTS),1):
        guard()
        if h==HEIGHTS[0]:
            continue
        folder = OUT/str(k)
        folder.mkdir(exist_ok=True)
        write(folder/f'{i}-{h}.json',trial(job,j))
    meta = seal(OUT)
    assert meta['n']==32
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__' and __debug__:
    run()
