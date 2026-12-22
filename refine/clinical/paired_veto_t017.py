"""E050. Paired-support challenge of E044 acceptances only."""
import numpy as np
from bitedata.refine import apply
from .overlap_t017 import topology,sample,Surface,StableFace,compare,stronger
from .rigid_vote_t017 import refine,search,displacement


def challenge(upper,lower,i,prior,pose,guard,seed=4105):
    guard()
    tri,_,good,_ = topology(*upper)
    x,u = sample(tri,good,[seed,i],8192)
    surf = StableFace(Surface(*lower))
    near = np.zeros(len(x),bool)
    for q in (prior,pose):
        guard()
        near |= surf.closest(apply(q,x))[0]<=2
    j = np.flatnonzero(near)[:2048]
    x,u = x[j],u[j]
    if len(j)<50:
        raise ValueError('expected E044 keep')
    target = refine(x[:512],u[:512],surf,pose,guard)
    if target is None:
        raise ValueError('expected refined pose')
    trials = []
    for phase in (0,15):
        seeds = search(x[:512],u[:512],surf,prior,phase,guard)
        for rank,(score,start) in enumerate(seeds[:3]):
            other = refine(x[:512],u[:512],surf,start,guard)
            if other is None:
                continue
            d = displacement(x,target,other)
            if d>=2:
                rows = compare(x,u,surf,target,other,guard)
                trials.append(dict(phase=phase,rank=rank,score=score,d=d,shared=rows,
                                   veto=stronger(rows,'winner')))
    if {r['phase'] for r in trials}!={0,15}:
        raise ValueError('expected two E044 control groups')
    veto = any(r['veto'] for r in trials)
    return (prior if veto else pose),dict(veto=veto,trials=trials,n=len(j))
