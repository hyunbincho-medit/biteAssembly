"""E083. Separate isolated surface defects from distributed overclosure."""
import numpy as np
from .test_budget_relief_t017 import (OUT as PREV, ROOT, panel, cases, read, seal, write,
                                      sampled, guard, reframe, evaluate, displacement, assess)
from .closure_relief_t017 import propose

OUT = ROOT/'E083/closure1'
SHAPES = ((3.19,.08),(3.93,.12))
SITES = ((-5.4,.6),(-3.4,2.6),(-.2,-2.2),(1.8,.2),(3.8,3.),(6.2,-1.8),(9.4,.2),(12.2,1.4))


def inputs():
    yield from panel()
    for j,(k,i,h,job,apex) in enumerate(cases(SHAPES,SITES,(.49,.56)),1):
        for tag,z in [('mild',.20),('large',.27)]:
            q = job[1].copy()
            q[2,3] = -z
            yield tag,8400+j,k,i,h,(job[0],q,*job[2:]),apex


def trial(job,apex,seed,j,paired):
    guard()
    q,up,low = job[1:4]
    m = sampled(job,seed)
    result,action = propose(m,up,low,q,guard)
    alt,u,l = reframe((m,*job[1:]),83001+j)
    other,again = propose(alt[0],alt[2],alt[3],alt[1],guard)
    error = None
    if result and other:
        error = displacement(m.up,result['selected'],np.linalg.inv(l)@other['selected']@u)
    poses = dict(base=q,**result)
    if paired:
        control,_ = assess(m,up,low,q,guard)
        poses['prior'] = control.get('selected',q)
    # The reference and injected point are used only after freezing all decisions.
    poses['truth'] = np.eye(4)
    metrics = evaluate(job,poses,apex,[83002,j])
    full = {name:displacement(m.up,p,np.eye(4)) for name,p in poses.items()}
    return dict(action=action,again=again,error=error,metrics=metrics,full=full)


def run():
    guard()
    assert seal(PREV)==read(PREV/'done.json')==dict(n=112,sha256='da3275ccd96e6972c7a369da1392bf13397d54b8b6911e85bcb2cdfce112fc18')
    OUT.mkdir(parents=True)
    for j,(tag,seed,k,i,h,job,apex) in enumerate(inputs(),1):
        guard()
        d = OUT/tag
        d.mkdir(exist_ok=True)
        write(d/f'{k}-{i}-{h}.json',trial(job,apex,seed,j,tag in ('mild','large')))
        if j%32==0:
            print('saved',j,flush=True)
    meta = seal(OUT)
    assert meta['n']==176
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__' and __debug__:
    run()
