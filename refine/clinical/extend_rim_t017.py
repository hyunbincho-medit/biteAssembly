"""E060. Check the next three seeds of the unsupported phase only."""
import numpy as np
from bitedata.refine import apply
from .paired_veto_t017 import topology,sample,Surface,StableFace,search,refine,displacement,compare,stronger


def extend(upper,lower,i,prior,pose,guard,trials,seed=4105):
    phases = {r['phase'] for r in trials if r['veto']}
    if phases not in ({0},{15}):
        raise ValueError('single phase required')
    phase = 15-next(iter(phases))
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
    target = refine(x[:512],u[:512],surf,pose,guard)
    if target is None:
        raise ValueError('missing incumbent')
    options = search(x[:512],u[:512],surf,prior,phase,guard)
    if len(options)>6 and options[5][0]==options[6][0]:
        return dict(phase=phase,tie=True,extra=[])
    extra = []
    for rank,(score,start) in enumerate(options[3:6],3):
        guard()
        other = refine(x[:512],u[:512],surf,start,guard)
        if other is None:
            continue
        d = displacement(x,target,other)
        if d>=2:
            rows = compare(x,u,surf,target,other,guard)
            extra.append(dict(phase=phase,rank=rank,score=score,d=d,shared=rows,
                              veto=stronger(rows,'winner')))
    return dict(phase=phase,tie=False,extra=extra)
