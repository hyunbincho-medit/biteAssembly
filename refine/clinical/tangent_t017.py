"""E018: multistart from tangent translations in the predicted contact region."""
import numpy as np
from .motion_guard import rigid
from .anchor_t017 import rotation_angle

SHIFT = 3.
COUNT = 6


def eligible(first, last):
    return (first['depth_mm']>=1.5 and first['suspected_mm2']>=10
            and last['valid']>=100 and 0<=last['contact_mm2']<50)


def offsets(points, normals):
    # Use an unoriented principal axis. The even grid contains both signs.
    normal = normals.mean(0)
    scale = np.linalg.norm(normal)
    if not np.isfinite(scale) or scale < .35:
        return []
    normal = normal/scale
    xy = points - points.mean(0)
    xy = xy - (xy@normal)[:,None]*normal
    _,s,v = np.linalg.svd(xy,full_matrices=False)
    if s[0] <= 1e-8 or s[1] >= .99*s[0]:
        return []
    x = v[0]
    y = np.cross(normal,x)
    return [SHIFT*(np.cos(a)*x+np.sin(a)*y) for a in np.arange(COUNT)*2*np.pi/COUNT]


def safe(old, new, count):
    return (count>=18 and new['valid']>=old['valid']
            and new['contact_mm2']>=max(50,1.5*old['contact_mm2'])
            and new['suspected_mm2']<=old['suspected_mm2']
            and new['depth_mm']<=old['depth_mm'])


def propose(mesh,low,ln,initial,previous):
    from .baseline import predict
    from .support import inspect_pose
    if not rigid(initial) or not rigid(previous):
        raise ValueError('invalid pose')
    first = mesh.evaluate(initial)[0]
    old = mesh.evaluate(previous)[0]
    if not eligible(first,old):
        return previous,dict(action='unchanged')
    q,_,_,normals,valid,_ = inspect_pose(mesh.up,mesh.un,mesh.mask,mesh.lower,previous)
    shifts = offsets(q[valid],normals[valid])
    if not shifts:
        return previous,dict(action='ambiguous')
    options = []
    for shift in shifts:
        seed = previous.copy()
        seed[:3,3] += shift
        pose,info = predict(mesh.up,low,ln,seed)
        if 'reason' in info or not rigid(pose) or rotation_angle(initial,pose)>12:
            continue
        delta = mesh.up @ (pose[:3,:3]-initial[:3,:3]).T + pose[:3,3]-initial[:3,3]
        motion = float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
        if not np.isfinite(motion) or motion>8:
            continue
        stats,mask,_ = mesh.evaluate(pose)
        if safe(old,stats,int(mask.sum())):
            key = (stats['contact_mm2'],stats['valid'],-motion)
            options.append((key,pose))
    if not options:
        return previous,dict(action='rejected')
    options.sort(key=lambda x:x[0],reverse=True)
    if len(options)>1 and options[0][0]==options[1][0]:
        return previous,dict(action='tie')
    key,pose = options[0]
    return pose,dict(action='tangent',motion=-key[2],accepted=len(options))
