"""E078. Replay E076, transfer to a new panel and include paired defects."""
import numpy as np
from .test_contact_relief_t017 import (OUT as SOURCE, guard, seal, write, read, cases, perturb,
                                       evaluate, reframe, displacement)
from .test_relief_ties_t017 import OUT as TIES
from .guarded_relief_t017 import assess

OUT = TIES.parent.parent/'E078'/'bounded1'
SHAPES = ((3.11,.1),(3.67,.14))
SITES = ((-6.2,1.4),(-4.2,-2.6),(.2,.2),(2.6,-1.4),(5.,3.4),(7.8,-3.),(9.8,1.8),(11.4,-.6))
HEIGHTS = (.34,.89,1.02)


def panel():
    for k,i,h,job,apex in cases():
        yield 'replay',k,i,h,job,apex
    for k,i,h,job,apex in cases(SHAPES,SITES,HEIGHTS):
        yield 'fresh',k,i,h,job,apex
        if h==1.02:
            other,_ = perturb(job,SITES[(i+3)%len(SITES)],h)
            yield 'double',k,i,h,other,apex


def run():
    guard()
    for root,h in ((SOURCE,'99c263b7f3ee485ba7055a63413e93f9c6c864f6b62c7668dc4e6d55fb5f2a93'),
                   (TIES,'4a77eb28d80b7e48c87caca2f2e3b02a60a83af9fbcbc0f7d6b6f19305e05481')):
        assert seal(root)==read(root/'done.json')==dict(n=48,sha256=h)
    OUT.mkdir(parents=True)
    def predict(job):
        m,q,up,low = job[:4]
        return assess(m,up,low,q,guard)
    for j,(tag,k,i,h,job,apex) in enumerate(panel(),1):
        guard()
        chosen,action = predict(job)
        alt,u,l = reframe(job,7801+j)
        second,again = predict(alt)
        error = None
        if chosen and second:
            error = displacement(job[0].up, chosen['selected'], np.linalg.inv(l)@second['selected']@u)
        metrics = evaluate(job, dict(base=job[1], **chosen), apex, [7802,j])
        row = dict(action=action,again=again,error=error,metrics=metrics)
        folder = OUT/tag
        folder.mkdir(exist_ok=True)
        write(folder/f'{k}-{i}-{h}.json',row)
        if j%16==0:
            print('saved',j)
    meta = seal(OUT)
    assert meta['n']==112
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
