"""E022. Tangential multistart under moderate depth and weak initial contact."""
import numpy as np
from .tangent_t017 import offsets, safe
from .motion_guard import rigid
from .anchor_t017 import rotation_angle


def eligible(first,old):
    return (.5<=first['depth_mm']<1.5 and 0<=first['contact_mm2']<=20 and
            first['suspected_mm2']>0 and old['valid']>=100 and 0<=old['contact_mm2']<50)


def choose(old,stats,count,motion):
    return (0<=motion<=6 and stats['contact_mm2']>=100 and safe(old,stats,count))


def propose(mesh,low,normals,initial,previous,guard):
    from .baseline import predict
    from .support import inspect_pose
    if not rigid(initial) or not rigid(previous):
        raise ValueError('invalid pose')
    old = mesh.evaluate(previous)[0]
    if not eligible(mesh.evaluate(initial)[0],old):
        return previous,dict(action='unchanged')
    q,_,_,n,valid,_ = inspect_pose(mesh.up,mesh.un,mesh.mask,mesh.lower,previous)
    starts = offsets(q[valid],n[valid])
    candidates = []
    reasons = dict(invalid=0,motion=0,unsafe=0,weak=0)
    for shift in starts:
        guard()
        seed = previous.copy()
        seed[:3,3] += shift
        pose,info = predict(mesh.up,low,normals,seed)
        if 'reason' in info or not rigid(pose) or rotation_angle(initial,pose)>12:
            reasons['invalid'] += 1
            continue
        d = mesh.up@(pose[:3,:3]-initial[:3,:3]).T + pose[:3,3]-initial[:3,3]
        motion = float(np.sqrt(np.mean(np.sum(d*d,axis=1))))
        cur,mask,_ = mesh.evaluate(pose)
        if choose(old,cur,int(mask.sum()),motion):
            candidates.append(((cur['contact_mm2'],cur['valid'],-motion),pose))
        elif not 0<=motion<=6:
            reasons['motion'] += 1
        elif not safe(old,cur,int(mask.sum())):
            reasons['unsafe'] += 1
        else:
            reasons['weak'] += 1
    detail = dict(accepted=len(candidates),rejects=reasons)
    if not candidates:
        return previous,dict(detail,action='rejected' if starts else 'ambiguous')
    candidates.sort(key=lambda pair:pair[0],reverse=True)
    key,pose = candidates[0]
    if len(candidates)>1 and candidates[1][0]==key:
        return previous,dict(detail,action='tie')
    return pose,dict(detail,action='moderate',motion=-key[2])
