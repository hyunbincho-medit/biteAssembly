"""E058. E051 plus complete accounting for observed boundary losses."""
import numpy as np
from .dual_rim_t017 import classify
from bitedata.refine import apply
from .paired_veto_t017 import topology,sample,Surface,StableFace,search,refine,displacement
from .anchor_t017 import rotation_angle


def rescue(mesh,initial,upper,lower,i,prior,pose,guard,trials,seed=4105):
    """The caller supplies only the audited E050 trial records."""
    guard()
    agreed = [t for t in trials if t['veto']]
    if {t['phase'] for t in agreed}!={0,15}:
        return prior,dict(reason='single')
    tri,_,good,_ = topology(*upper)
    x,u = sample(tri,good,[seed,i],8192)
    surf = StableFace(Surface(*lower))
    near = np.zeros(len(x),bool)
    for q in (prior,pose):
        guard()
        near |= surf.closest(apply(q,x))[0]<=2
    j = np.flatnonzero(near)[:512]
    x,u = x[j],u[j]
    options = []
    for phase in (0,15):
        seeds = search(x,u,surf,prior,phase,guard)
        for t in agreed:
            if t['phase']!=phase:
                continue
            score,start = seeds[t['rank']]
            if score!=t['score']:
                raise ValueError('seed mismatch')
            p = refine(x,u,surf,start,guard)
            if p is None:
                raise ValueError('missing rigid rival')
            options.append(p)
    spread = max(displacement(mesh.up,a,b) for a in options for b in options)
    if spread>.5:
        return prior,dict(reason='spread',spread=spread)
    # Fixed order. Never select the most favorable evaluation result.
    best = options[0]
    before,_,old = mesh.evaluate(prior)
    stats,mask,current = mesh.evaluate(best)
    lost = old&~current
    evidence = classify(mesh,lower,best,lost,guard)
    unresolved = int((lost&~evidence).sum())
    angle = rotation_angle(initial,best)
    motion = displacement(mesh.up,initial,best)
    count = int(mask.sum())
    accepted = (angle<=12 and motion<=6 and count>=18 and stats['contact_mm2']>=100
                and unresolved==0 and stats['suspected_mm2']==stats['depth_mm']==0)
    info = dict(reason='accepted' if accepted else 'geometry',spread=spread,
                valid=stats['valid'],before=before['valid'],contact=float(stats['contact_mm2']),
                loss=int(lost.sum()),unresolved=unresolved,count=count,depth=stats['depth_mm'],suspected=float(stats['suspected_mm2']),
                angle=angle,motion=motion)
    return (best if accepted else prior),info
