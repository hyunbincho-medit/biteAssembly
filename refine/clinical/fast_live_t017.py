"""E027. Independent live E022 implementation with exact band-limited solves.

Only the 3 mm W07 queries are shortened. The sparse 7 mm branch is unchanged.
"""
import numpy as np
from bitedata.refine import apply
from .band_tree_t017 import predict
from .motion_guard import rigid
from .release import supported,release_step
from .support import inspect_pose,footprint
from .retain import decide
from .anchor_t017 import propose as anchor,rotation_angle
from .route_t017 import branch
from .bounded_t017 import propose as bounded
from .moderate_t017 import eligible,choose
from .tangent_t017 import offsets,safe


def start_pose(mesh,low,ln,start):
    def surface(p):
        return inspect_pose(mesh.up,mesh.un,mesh.mask,mesh.lower,p)
    first = footprint(*surface(start))
    if supported(first):
        return start,first
    base,log = predict(mesh.up,low,ln,start)
    if 'reason' in log:
        raise ValueError('invalid input')
    if first['valid']<100 or first['neg_rms']>.23:
        return base,first
    diff = apply(base,mesh.up)-apply(start,mesh.up)
    # E009 never retains a release over 1.8 mm.
    if np.sqrt(np.mean((diff**2).sum(1)))>1.8:
        return base,first
    points = surface(base)
    stats = footprint(*points)
    if stats['valid']<100 or stats['contact']<18 or stats['p05']>=.12:
        return base,first
    q,_,s,n,m,_ = points
    proposal = release_step(q,s,n,m)@base
    if not rigid(proposal):
        return base,first
    after = s[m]+((apply(proposal,mesh.up)[m]-q[m])*n[m]).sum(1)
    loss = lambda v: np.square(np.maximum(.12-v,0)).mean()
    if loss(after)>=loss(s[m]) or np.sum(after<-.5)>np.sum(s[m]<-.5):
        return base,first
    return (proposal if decide(mesh,start,base,proposal)[0] else base),first


def search(mesh,low,ln,start,prior,old,mode,guard):
    q,_,_,n,valid,_ = inspect_pose(mesh.up,mesh.un,mesh.mask,mesh.lower,prior)
    shifts = offsets(q[valid],n[valid])
    options = []
    for delta in shifts:
        guard()
        seed = prior.copy()
        seed[:3,3] += delta
        p,log = predict(mesh.up,low,ln,seed)
        if 'reason' in log or not rigid(p) or rotation_angle(start,p)>12:
            continue
        d = mesh.up@(p[:3,:3]-start[:3,:3]).T + p[:3,3]-start[:3,3]
        motion = float(np.sqrt(np.mean(np.sum(d*d,axis=1))))
        if not 0<=motion<=8:
            continue
        stats,mask,_ = mesh.evaluate(p)
        count = int(mask.sum())
        ok = choose(old,stats,count,motion) if mode=='moderate' else safe(old,stats,count)
        if ok:
            options.append(((stats['contact_mm2'],stats['valid'],-motion),p))
    if not options:
        return prior,'rejected' if shifts else 'ambiguous'
    options.sort(key=lambda x:x[0],reverse=True)
    key,p = options[0]
    if len(options)>1 and key==options[1][0]:
        return prior,'tie'
    if key[0]<100:
        return prior,'weak'
    return p,'tangent' if mode=='strong' else 'moderate'


def refine_pose(mesh,low,ln,initial,guard):
    guard()
    candidate,first = start_pose(mesh,low,ln,initial)
    d = apply(candidate,mesh.up)-apply(initial,mesh.up)
    motion = float(np.sqrt(np.mean(np.sum(d*d,axis=1))))
    prior,_ = anchor(mesh,initial,candidate,first,motion)
    a,b = mesh.evaluate(initial)[0],mesh.evaluate(prior)[0]
    mode = 'moderate' if eligible(a,b) else branch(a,b)
    guard()
    if mode=='keep':
        final,action = prior,'unchanged'
    elif mode=='bounded':
        final,info = bounded(mesh,low,ln,initial,prior)
        action = info['action']
    else:
        final,action = search(mesh,low,ln,initial,prior,b,mode,guard)
    guard()
    if not rigid(final):
        raise ValueError('nonrigid output')
    return prior,final,dict(route=mode,action=action)
