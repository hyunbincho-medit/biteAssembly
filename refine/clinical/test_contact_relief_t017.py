"""E076. Fixed near-reference starts on new synthetic defects, no model rerun."""
import numpy as np
from .test_relieve_t017 import (OUT as PREV, guard, read, write, seal, evaluate, warnings,
                                reframe, displacement)
from .test_distort_t017 import fixture
from .test_region_panel_t017 import observed
from .test_spike_t017 import perturb, apex_depth
from .contact_relief_t017 import compare

OUT = PREV.parent.parent/'E076'/'contact1'
SHAPES = ((3.23,.12), (3.45,.09))
SITES = ((-5.8,-3.4), (-3.,.6), (-.6,1.), (1.,-2.6), (4.6,3.), (8.2,-1.), (10.6,2.2), (12.2,-3.))
HEIGHTS = (.29,.91,1.07)


def cases(shapes=SHAPES, sites=SITES, heights=HEIGHTS):
    for k,(period,amp) in enumerate(shapes):
        guard()
        m,_,_,upper,lower = fixture(period, k%2, amp)
        pose = np.eye(4)
        pose[:3,3] = np.array([.018,-.012,.009])*(1-2*(k%2))
        job = observed((m,pose,upper,lower,k,pose,pose,guard),'flat')
        for i,site in enumerate(sites):
            for h in heights:
                guard()
                args, apex = perturb(job, site, h)
                yield k,i,h,args,apex


def predict(job):
    guard()
    m, q, up, low = job[:4]
    signals = warnings(up, low, q, guard)
    if len(signals)!=1:
        return len(signals), {}
    return 1,compare(m, q, signals[0])


def trial(job, apex, j, fn=predict, seed=7601):
    n, poses = fn(job)
    other, u, l = reframe(job, seed+j)
    count, alt = fn(other)
    assert count==n and poses.keys()==alt.keys()
    err = max((displacement(job[0].up, p, np.linalg.inv(l)@alt[k]@u)
               for k,p in poses.items()), default=0.)
    # The injected site is used only after all proposals are frozen.
    report = evaluate(job, dict(base=job[1], **poses), apex, [seed+1,j])
    return dict(n=n, error=err, metrics=report)


def run():
    guard()
    OUT.mkdir(parents=True)
    for j,(k,i,h,job,apex) in enumerate(cases(),1):
        d = OUT/str(k)
        d.mkdir(exist_ok=True)
        write(d/f'{i}-{h}.json', trial(job,apex,j))
        if j%12==0:
            print('saved',j)
    meta = seal(OUT)
    assert meta['n']==48
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
