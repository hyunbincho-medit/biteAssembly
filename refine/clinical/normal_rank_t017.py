"""E036. Rank coarse starts by opposing normals, veto separated near-ties."""
import numpy as np
from scipy.spatial import cKDTree
from .anchor_t017 import rotation_angle
from .band_tree_t017 import predict
from .interleave_t017 import eligible, qualifies, directions
from .motion_guard import rigid
from .support import inspect_pose
from .tangent_t017 import offsets


def seeds(points, upper_normals, normals, low, ln, guard):
    grid = offsets(points, normals)
    if not grid:
        return []
    grid = np.array(grid + directions(points, normals))
    axis = normals.mean(0)
    axis /= np.linalg.norm(axis)
    tree = cKDTree(low)
    lengths = np.linalg.norm(ln, axis=1, keepdims=True)
    if not np.all(np.isfinite(lengths) & (lengths>0)):
        return []
    ln = ln/lengths
    ranked = []
    for shift in np.vstack((grid, grid*5/3)):
        guard()
        q = points+shift
        d,j = tree.query(q)
        # Estimate closure from the nearer half, guarding against missing teeth.
        near = (d<=2.) & ((ln[j]*upper_normals).sum(1)<=-.5)
        if near.sum()<max(50,len(q)/2):
            continue
        gap = np.median((q[near]-low[j[near]])@axis)
        step = shift + np.clip(.1-gap,-1.5,0.)*axis
        d,j = tree.query(points+step)
        face = np.maximum(0.,-(ln[j]*upper_normals).sum(1))
        # Fixed denominator. Missing points cannot inflate a small patch's vote.
        score = np.mean(face**4 * np.exp(-.5*(d/.7)**2))
        if score>0:
            ranked.append((round(float(score),10),step))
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


def displacement(up,a,b):
    delta = up@(a[:3,:3]-b[:3,:3]).T + (a[:3,3]-b[:3,3])
    return float(np.sqrt((delta**2).sum(1).mean()))


def select(up, prior, options):
    if not options:
        return prior,'rejected'
    options.sort(key=lambda pair:pair[0],reverse=True)
    key,best = options[0]
    for other,p in options[1:]:
        if key==other or (other[0]>=.9*key[0] and displacement(up,p,best)>2.):
            return prior,'conflict'
    return best,'ranked'


def propose(mesh, low, ln, start, prior, guard):
    if not (rigid(start) and rigid(prior)):
        raise ValueError('nonrigid input')
    guard()
    old = mesh.evaluate(prior)[0]
    if not eligible(mesh.evaluate(start)[0], old):
        return prior,dict(action='unchanged')
    q,_,_,n,m,_ = inspect_pose(mesh.up,mesh.un,mesh.mask,mesh.lower,prior)
    shifts = seeds(q[m],mesh.un[m]@prior[:3,:3].T,n[m],low,ln,guard)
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
        if not 0<=motion<=8:
            continue
        guard()
        new,mask,_ = mesh.evaluate(p)
        if qualifies(old,new,int(mask.sum()),motion):
            options.append(((new['contact_mm2'],new['valid'],-motion),p))
    pose,action = select(mesh.up,prior,options)
    return pose,dict(action=action,tries=len(shifts),accepted=len(options))
