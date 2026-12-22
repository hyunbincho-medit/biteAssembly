"""E038. Retry E022 skips with reciprocal, opposing coarse correspondences."""
import numpy as np
from scipy.spatial import cKDTree
from .normal_rank_t017 import (directions, displacement, inspect_pose, offsets, predict,
                               rigid, rotation_angle, select)
from .interleave_t017 import qualifies
from .moderate_t017 import eligible


def reciprocal(tree, low, index, step):
    # Translating the query cloud is equivalent to subtracting its translation
    # from the return queries. A target can vote for at most one source.
    _,back = tree.query(low[index]-step)
    return back==np.arange(len(index))


def starts(points, upper, normals, low, ln, guard, mutual=True):
    base = offsets(points,normals)
    if not base:
        return []
    grid = np.array(base+directions(points,normals))
    axis = normals.mean(0)
    axis /= np.linalg.norm(axis)
    sizes = np.linalg.norm(ln,axis=1,keepdims=True)
    if not np.all(np.isfinite(sizes)&(sizes>0)):
        return []
    ln = ln/sizes
    source,target = cKDTree(points),cKDTree(low)
    ranked = []
    for shift in np.vstack((grid,grid*5/3)):
        guard()
        q = points+shift
        d,j = target.query(q)
        near = (d<=2.) & ((ln[j]*upper).sum(1)<=-.5)
        if near.sum()<max(50,len(points)/2):
            continue
        gap = np.median((q[near]-low[j[near]])@axis)
        step = shift+np.clip(.1-gap,-1.5,0.)*axis
        d,j = target.query(points+step)
        face = -(ln[j]*upper).sum(1)
        use = face>=.5
        if mutual:
            use &= reciprocal(source,low,j,step)
        score = round(float(np.sum(face[use]**4*np.exp(-.5*(d[use]/.7)**2))/len(points)),10)
        if score>0:
            ranked.append((score,step))
    ranked.sort(key=lambda item:item[0],reverse=True)
    chosen = []
    for i,(score,step) in enumerate(ranked):
        if any(np.linalg.norm(step-x)<1.8 for x in chosen):
            continue
        if i+1<len(ranked) and score==ranked[i+1][0]:
            return []
        chosen.append(step)
        if len(chosen)==3:
            break
    return chosen


def propose(mesh,low,ln,start,prior,guard,*,mutual=True):
    guard()
    if not (rigid(start) and rigid(prior)):
        raise ValueError('nonrigid input')
    old = mesh.evaluate(prior)[0]
    if not eligible(mesh.evaluate(start)[0],old):
        return prior,dict(action='unchanged')
    q,_,_,n,m,_ = inspect_pose(mesh.up,mesh.un,mesh.mask,mesh.lower,prior)
    shifts = starts(q[m],mesh.un[m]@prior[:3,:3].T,n[m],low,ln,guard,mutual)
    if not shifts:
        return prior,dict(action='ambiguous')
    options = []
    for step in shifts:
        guard()
        seed = prior.copy()
        seed[:3,3] += step
        p,log = predict(mesh.up,low,ln,seed)
        if 'reason' in log or not rigid(p) or rotation_angle(start,p)>12:
            continue
        motion = displacement(mesh.up,p,start)
        if not 0<=motion<=6:
            continue
        guard()
        new,mask,_ = mesh.evaluate(p)
        if qualifies(old,new,int(mask.sum()),motion):
            options.append(((new['contact_mm2'],new['valid'],-motion),p))
    pose,action = select(mesh.up,prior,options)
    return pose,dict(action=action,tries=len(shifts),accepted=len(options))
