"""E068. Reuse the two search grids and their rigid poses within one decision."""
import numpy as np
from bitedata.refine import apply
from .paired_veto_t017 import (topology,sample,Surface,StableFace,search,refine,
                                compare,stronger,displacement)
from .spatial_rim_t017 import blocks,supported,rotation_angle,classify


def review(upper,lower,i,prior,pose,guard):
    guard()
    tri,_,good,_ = topology(*upper)
    x,u = sample(tri,good,[4105,i],8192)
    surf = StableFace(Surface(*lower))
    near = np.zeros(len(x),bool)
    for q in (prior,pose):
        guard()
        near |= surf.closest(apply(q,x))[0]<=2
    j = np.flatnonzero(near)[:2048]
    if len(j)<50:
        raise ValueError('expected E045 keep')
    x,u = x[j],u[j]
    target = refine(x[:512],u[:512],surf,pose,guard)
    if target is None:
        raise ValueError('invalid E045 keep')
    present,options = set(),[]
    for phase in (0,15):
        seeds = search(x[:512],u[:512],surf,prior,phase,guard)
        for _,start in seeds[:3]:
            q = refine(x[:512],u[:512],surf,start,guard)
            if q is None or displacement(x,target,q)<2:
                continue
            present.add(phase)
            if stronger(compare(x,u,surf,target,q,guard),'winner'):
                options.append((phase,q))
    if present!={0,15}:
        raise ValueError('missing control')
    return options,(tri,good,surf,target)


def predict(mesh,initial,upper,lower,i,prior,pose,guard):
    options,context = review(upper,lower,i,prior,pose,guard)
    if not options:
        return pose,dict(action='keep')
    n = len(options)
    def reject(reason):
        return prior,dict(action='rollback',reason=reason,votes=n)
    if n==1:
        tri,good,surf,target = context
        a,b = sample(tri,good,[6401,i],8192)
        if not supported(blocks(a,b,surf,target,options[0][1],guard)):
            return reject('unsupported')
    else:
        if len({phase for phase,_ in options})!=2:
            return reject('single')
        if any(displacement(mesh.up,a,b)>.5 for _,a in options for _,b in options):
            return reject('spread')
    guard()
    q = options[0][1]
    old = mesh.evaluate(prior)[2]
    stats,mask,valid = mesh.evaluate(q)
    lost = old&~valid
    unresolved = lost&~classify(mesh,lower,q,lost,guard)
    if not (rotation_angle(initial,q)<=12 and displacement(mesh.up,initial,q)<=6
            and mask.sum()>=18 and stats['contact_mm2']>=100 and not unresolved.any()
            and stats['suspected_mm2']==stats['depth_mm']==0):
        return reject('geometry')
    return q,dict(action='regions' if n==1 else 'consensus',reason='accepted',votes=n)
