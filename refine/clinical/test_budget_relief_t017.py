"""E082. Paired E078 and constrained extension on identical two-layer samples."""
import numpy as np
from .test_cross_sample_t017 import (ROOT, DENSE, OUT as SOURCE, sampled, guard,
                                    cases, read, seal, write, SHAPES, SITES, HEIGHTS)
from .test_guarded_relief_t017 import reframe, evaluate, perturb, displacement
from .budget_relief_t017 import propose, assess

OUT = ROOT/'E082/budget1'
NEW = (((3.05,.11),(3.54,.13)),
       ((-6.6,-1.8),(-4.6,2.2),(-1.4,-.2),(2.2,2.6),(4.2,-2.2),(7.,1.4),(9.,-3.),(11.8,3.)),
       (.33,.88,1.04))


def panel():
    for j,(k,i,h,job,apex) in enumerate(cases(SHAPES,SITES,HEIGHTS),1):
        yield 'replay',8000+j,k,i,h,job,apex
    for j,(k,i,h,job,apex) in enumerate(cases(*NEW),1):
        yield 'fresh',8200+j,k,i,h,job,apex
        if h==NEW[2][-1]:
            pair,_ = perturb(job,NEW[1][(i+3)%8],h)
            yield 'double',8300+j,k,i,h,pair,apex


def trial(job,apex,seed,j):
    guard()
    q,up,low = job[1:4]
    m = sampled(job,seed)
    prior,old = assess(m,up,low,q,guard)
    picked,action = propose(m,up,low,q,guard)
    if old!='review':
        assert old==action and prior.keys()==picked.keys()
        if prior:
            assert np.array_equal(prior['selected'],picked['selected'])
    alt,u,l = reframe((m,*job[1:]),82001+j)
    other,again = propose(alt[0],alt[2],alt[3],alt[1],guard)
    error = full = drift = None
    if other and picked:
        p = picked['selected']
        error = displacement(m.up,p,np.linalg.inv(l)@other['selected']@u)
        full = displacement(m.up,p,np.eye(4))
        drift = displacement(m.up,p,q)
    metrics = evaluate(job,dict(base=q,**picked),apex,[82002,j])
    return dict(old=old,action=action,again=again,error=error,full=full,drift=drift,metrics=metrics)


def run():
    guard()
    for path,n,h in [(SOURCE,32,'31e181fe89554a9e917c1f573e272d465c37104419924a72648648a9721fa9bf'),
                     (DENSE,48,'3495287279936fc2992656ecd009d9e16fd166481fb478b7381532473b777a74')]:
        assert read(path/'done.json')==seal(path)==dict(n=n,sha256=h)
    OUT.mkdir(parents=True)
    for j,(tag,seed,k,i,h,job,apex) in enumerate(panel(),1):
        guard()
        d = OUT/tag
        d.mkdir(exist_ok=True)
        write(d/f'{k}-{i}-{h}.json',trial(job,apex,seed,j))
        if j%32==0:
            print('saved',j,flush=True)
    meta = seal(OUT)
    assert meta['n']==112
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__' and __debug__:
    run()
