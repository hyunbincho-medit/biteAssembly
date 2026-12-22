"""E035. Look between the six previous tangent starts after a failed strong search."""
from math import isfinite
import numpy as np
from .anchor_t017 import rotation_angle
from .band_tree_t017 import predict
from .motion_guard import rigid
from .support import inspect_pose
from .tangent_t017 import offsets


def eligible(first, old):
    if not all(isfinite(d[k]) and d[k]>=0 for d in (first,old)
               for k in ('valid','contact_mm2','depth_mm','suspected_mm2')):
        return False
    return (first['depth_mm']>=1.5 and first['suspected_mm2']>=10
            and old['valid']>=100 and old['contact_mm2']<50)


def directions(points, normals):
    prev = offsets(points, normals)
    if not prev:
        return []
    # Each bisector of adjacent radius-3 vectors also has length 3 after scaling.
    return list((prev + np.roll(prev, -1, axis=0))/np.sqrt(3.))


def qualifies(old, new, count, motion):
    return (0<=motion<=8 and count>=18 and new['valid']>=old['valid']
            and new['contact_mm2']>=100 and new['depth_mm']==new['suspected_mm2']==0)


def propose(mesh, low, ln, start, prior, guard):
    if not (rigid(start) and rigid(prior)):
        raise ValueError('nonrigid input')
    guard()
    old = mesh.evaluate(prior)[0]
    if not eligible(mesh.evaluate(start)[0], old):
        return prior, dict(action='unchanged')
    q,_,_,n,m,_ = inspect_pose(mesh.up,mesh.un,mesh.mask,mesh.lower,prior)
    shifts = directions(q[m], n[m])
    options = []
    for shift in shifts:
        guard()
        seed = prior.copy()
        seed[:3,3] += shift
        p,log = predict(mesh.up,low,ln,seed)
        if 'reason' in log or not rigid(p) or rotation_angle(start,p)>12:
            continue
        delta = mesh.up@(p[:3,:3]-start[:3,:3]).T + p[:3,3]-start[:3,3]
        motion = float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
        if not 0<=motion<=8:
            continue
        guard()
        new,mask,_ = mesh.evaluate(p)
        if qualifies(old,new,int(mask.sum()),motion):
            options.append(((new['contact_mm2'],new['valid'],-motion),p))
    if not options:
        return prior,dict(action='rejected' if shifts else 'ambiguous')
    options.sort(key=lambda z:z[0],reverse=True)
    if len(options)>1 and options[0][0]==options[1][0]:
        return prior,dict(action='tie')
    return options[0][1],dict(action='interleave',accepted=len(options))
