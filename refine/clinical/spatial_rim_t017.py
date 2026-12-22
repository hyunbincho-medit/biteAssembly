"""E064. Require a paired advantage in each of four spatially distinct regions."""
import numpy as np
from bitedata.refine import apply
from .paired_veto_t017 import topology,sample,Surface,StableFace,search,refine,displacement
from .support import inspect_pose
from .dual_rim_t017 import classify
from .anchor_t017 import rotation_angle


def regions(x):
    """Farthest-point centers, assigned by Euclidean distance in upper coordinates."""
    if len(x)<200:
        return None
    d = ((x-x.mean(0))**2).sum(1)
    distances = []
    for _ in range(4):
        if d.max()<1.e-8:
            return None
        distances.append(((x-x[d.argmax()])**2).sum(1))
        d = np.min(distances,axis=0)
    return np.argmin(distances,axis=0)


def blocks(x,u,surf,target,candidate,guard):
    common = np.ones(len(x),bool)
    stats = []
    for p in (target,candidate):
        guard()
        _,d,s,n,m,_ = inspect_pose(x,u,np.ones(len(x),bool),surf,p)
        common &= m
        cos = ((u@p[:3,:3].T)*n).sum(1)
        stats.append((cos**4*np.exp(-.5*((s-.1)/.2)**2),d,s))
    zone = regions(x[common])
    if zone is None:
        return []
    result = []
    for k in range(4):
        j = np.flatnonzero(common)[zone==k]
        a = stats[0][0]
        b,d,s = stats[1]
        result.append(dict(n=len(j),old=float(a[j].mean()),new=float(b[j].mean()),
                           contact=int((d[j]<=.3).sum()),deep=int((s[j]<-.5).sum())))
    return result


def supported(rows):
    return len(rows)==4 and all(r['n']>=50 and r['contact']>=18 and not r['deep']
                                and r['old']<.98*r['new'] for r in rows)


def evaluate(mesh,initial,upper,lower,i,prior,pose,guard,trials):
    """Use the unique original winner only. Other trials are negative controls."""
    guard()
    tri,_,good,_ = topology(*upper)
    surf = StableFace(Surface(*lower))
    x,u = sample(tri,good,[4105,i],8192)
    near = np.zeros(len(x),bool)
    for p in (prior,pose):
        guard()
        near |= surf.closest(apply(p,x))[0]<=2
    j = np.flatnonzero(near)[:512]
    x,u = x[j],u[j]
    target = refine(x,u,surf,pose,guard)
    if target is None:
        raise ValueError('invalid E045 keep')
    a,b = sample(tri,good,[6401,i],8192)
    searches = {}
    accepted = []
    records = []
    for t in trials:
        guard()
        phase = t['phase']
        if phase not in searches:
            searches[phase] = search(x,u,surf,prior,phase,guard)
        score,start = searches[phase][t['rank']]
        if score!=t['score']:
            raise ValueError('inconsistent challenger')
        p = refine(x,u,surf,start,guard)
        if p is None:
            raise ValueError('invalid challenger')
        rows = blocks(a,b,surf,target,p,guard)
        ok = supported(rows)
        records.append(dict(phase=phase,rank=t['rank'],rows=rows,ok=ok))
        if t['veto'] and ok:
            accepted.append(p)
    info = dict(records=records,reason='unsupported')
    if len(accepted)!=1 or sum(t['veto'] for t in trials)!=1:
        return prior,info
    q = accepted[0]
    _,_,old = mesh.evaluate(prior)
    stats,mask,valid = mesh.evaluate(q)
    lost = old&~valid
    missing = int((lost&~classify(mesh,lower,q,lost,guard)).sum())
    angle = rotation_angle(initial,q)
    motion = displacement(mesh.up,initial,q)
    count = int(mask.sum())
    safe = (angle<=12 and motion<=6 and count>=18 and stats['contact_mm2']>=100
            and missing==0 and stats['suspected_mm2']==stats['depth_mm']==0)
    info.update(reason='accepted' if safe else 'geometry',angle=angle,motion=motion,
                count=count,missing=missing,stats=stats)
    return (q if safe else prior),info
