"""E062. Verify a single-phase winner on fresh samples bracketing the phase."""
import numpy as np
from bitedata.refine import apply
from .paired_veto_t017 import topology,sample,Surface,StableFace,search,refine,displacement,compare,stronger
from .dual_rim_t017 import classify
from .anchor_t017 import rotation_angle


def predict(mesh,initial,upper,lower,i,prior,pose,guard,trials):
    winners = [t for t in trials if t['veto']]
    phases = {t['phase'] for t in winners}
    if phases not in ({0},{15}):
        raise ValueError('one supported phase required')
    phase = next(iter(phases))
    guard()
    tri,_,good,_ = topology(*upper)
    surf = StableFace(Surface(*lower))
    poses,groups = [],[]
    for seed,angle in ((4105,phase),(6201,phase-7.5),(6202,phase+7.5)):
        guard()
        x,u = sample(tri,good,[seed,i],8192)
        near = np.zeros(len(x),bool)
        for q in (prior,pose):
            guard()
            near |= surf.closest(apply(q,x))[0]<=2
        j = np.flatnonzero(near)[:2048]
        x,u = x[j],u[j]
        g = dict(seed=seed,angle=angle,n=len(j),support=[])
        groups.append(g)
        if len(j)<1024:
            continue
        target = refine(x[:512],u[:512],surf,pose,guard)
        options = search(x[:512],u[:512],surf,prior,angle,guard)
        if target is None or (len(options)>3 and options[2][0]==options[3][0]):
            continue
        for rank,(score,start) in enumerate(options[:3]):
            candidate = refine(x[:512],u[:512],surf,start,guard)
            if candidate is None or displacement(x,target,candidate)<2:
                continue
            rows = compare(x,u,surf,target,candidate,guard)
            if stronger(rows,'winner'):
                poses.append(candidate)
                g['support'].append(dict(rank=rank,score=score,shared=rows))
        if seed==4105 and g['support']!=[{k:t[k] for k in ('rank','score','shared')} for t in winners]:
            raise ValueError('inconsistent baseline')
    if any(not g['support'] for g in groups):
        return prior,dict(reason='missing',groups=groups)
    spread = max(displacement(mesh.up,a,b) for a in poses for b in poses)
    detail = dict(groups=groups,spread=spread)
    if spread>.5:
        return prior,dict(reason='spread',**detail)
    best = poses[0]
    before,_,old = mesh.evaluate(prior)
    stats,mask,current = mesh.evaluate(best)
    lost = old&~current
    unresolved = int((lost&~classify(mesh,lower,best,lost,guard)).sum())
    angle = rotation_angle(initial,best)
    motion = displacement(mesh.up,initial,best)
    count = int(mask.sum())
    ok = (angle<=12 and motion<=6 and count>=18 and stats['contact_mm2']>=100
          and unresolved==0 and stats['suspected_mm2']==stats['depth_mm']==0)
    info = dict(reason='accepted' if ok else 'geometry',angle=angle,motion=motion,count=count,
                contact=stats['contact_mm2'],loss=int(lost.sum()),unresolved=unresolved,
                depth=stats['depth_mm'],suspected=stats['suspected_mm2'],**detail)
    return (best if ok else prior),info
