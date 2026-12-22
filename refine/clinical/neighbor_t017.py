"""E037. Challenge an accepted strong correction from its own tangent plane."""
import numpy as np
from .normal_rank_t017 import (displacement, eligible, inspect_pose, predict,
                               rigid, rotation_angle, seeds, select)


def active(first, anchor, current):
    return eligible(first,anchor) and current['contact_mm2']>=100


def support(mesh, pose):
    _,d,_,n,m,_ = inspect_pose(mesh.up,mesh.un,mesh.mask,mesh.lower,pose)
    upper = mesh.un[m]@pose[:3,:3].T
    dots = np.clip(-(upper*n[m]).sum(1),0,1)
    return float(np.sum(dots**4*np.exp(-.5*(d[m]/.3)**2))/len(mesh.up))


def improves(old, new, contacts, before, after):
    return (contacts>=18 and new['valid']>=old['valid'] and
            new['contact_mm2']>=1.1*old['contact_mm2'] and
            new['depth_mm']==new['suspected_mm2']==0 and
            0<before and 1.25*before<=after<=1.)


def propose(mesh, low, ln, start, anchor, current, guard):
    guard()
    if not all(map(rigid,(start,anchor,current))):
        raise ValueError('nonrigid input')
    old = mesh.evaluate(current)[0]
    if not active(mesh.evaluate(start)[0],mesh.evaluate(anchor)[0],old):
        return current,dict(action='unchanged')
    q,_,_,n,m,_ = inspect_pose(mesh.up,mesh.un,mesh.mask,mesh.lower,current)
    shifts = seeds(q[m],mesh.un[m]@current[:3,:3].T,n[m],low,ln,guard)
    before = support(mesh,current)
    choices = []
    for shift in shifts:
        guard()
        seed = current.copy()
        seed[:3,3] += shift
        pose,info = predict(mesh.up,low,ln,seed)
        if 'reason' in info or not rigid(pose) or rotation_angle(start,pose)>12:
            continue
        motion = displacement(mesh.up,pose,start)
        if not (motion<=8 and displacement(mesh.up,pose,current)>2):
            continue
        guard()
        new,mask,_ = mesh.evaluate(pose)
        if improves(old,new,int(mask.sum()),before,support(mesh,pose)):
            choices.append(((new['contact_mm2'],new['valid'],-motion),pose))
    pose,action = select(mesh.up,current,choices)
    return pose,dict(action='neighbor' if action=='ranked' else action,
                     tries=len(shifts),accepted=len(choices))
