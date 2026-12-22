"""E048. Check a proposed E045 replacement on paired visible upper samples."""
import numpy as np
from bitedata.refine import apply
from .replicate_t017 import sample, StableFace
from .rigid_vote_t017 import refine
from .support import inspect_pose
from .surface import Surface, topology


def compare(x,u,lower,target,winner,guard):
    masks = []
    qualities = []
    for p in (target,winner):
        guard()
        _,d,s,n,m,_ = inspect_pose(x,u,np.ones(len(x),bool),lower,p)
        cos = ((u@p[:3,:3].T)*n).sum(1)
        masks.append(m)
        qualities.append((cos**4*np.exp(-.5*((s-.1)/.2)**2),d,s))
    common = masks[0]&masks[1]
    rows = []
    for start in (0,512):
        guard()
        used = common.copy()
        used[:start] = False
        stats = []
        for mask,(a,d,s) in zip(masks,qualities):
            stats.append(dict(valid=int(mask[start:].sum()),contact=int((used&(d<=.3)).sum()),
                              deep=int((used&(s<-.5)).sum()),score=float(a[used].sum()/max(1,used.sum()))))
        rows.append(dict(n=int(used.sum()),target=stats[0],winner=stats[1]))
    return rows


def stronger(rows,name):
    for r in rows:
        z = r[name]
        other = r['winner' if name=='target' else 'target']
        if (r['n']<50 or z['contact']<18 or z['deep'] or
                other['score']>=.98*z['score']):
            return False
    return True


def predict(upper,lower,i,prior,pose,winner,guard,seed=4105):
    """Only called after a verified E041 keep and E045 replace."""
    guard()
    tri,_,good,_ = topology(*upper)
    x,u = sample(tri,good,[seed,i],8192)
    surf = StableFace(Surface(*lower))
    near = np.zeros(len(x),bool)
    for p in (prior,pose):
        guard()
        near |= surf.closest(apply(p,x))[0]<=2
    j = np.flatnonzero(near)[:2048]
    if len(j)<1024:
        raise ValueError('missing replacement support')
    x,u = x[j],u[j]
    target = refine(x[:512],u[:512],surf,pose,guard)
    if target is None:
        raise ValueError('missing refined candidate')
    rows = compare(x,u,surf,target,winner,guard)
    if stronger(rows,'winner'):
        return winner,dict(action='replace',shared=rows)
    if stronger(rows,'target'):
        return pose,dict(action='keep',shared=rows)
    return prior,dict(action='rollback',shared=rows)
