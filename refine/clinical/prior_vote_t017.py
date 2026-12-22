"""E040. Search around rollback, using translations for verification only."""
import numpy as np
from .area_vote_t017 import support, inspect_pose, offsets, directions
from .normal_rank_t017 import displacement
from .stable_face_t017 import StableFace


def polish(x, u, lower, seed, guard):
    pose = seed.copy()
    for _ in range(6):
        guard()
        _,_,s,n,m,_ = inspect_pose(x,u,np.ones(len(x),bool),lower,pose)
        if m.sum()<50:
            return None
        a = n[m]
        step = np.linalg.solve(a.T@a + .01*len(a)*np.eye(3), a.T@(.1-s[m]))
        step *= .6/max(.6,np.linalg.norm(step))
        shift = pose[:3,3]+step-seed[:3,3]
        pose[:3,3] = seed[:3,3]+shift*(1.5/max(1.5,np.linalg.norm(shift)))
        if np.linalg.norm(step)<1e-4:
            break
    return pose


def challenge(points, normals, surface, pose, prior, guard):
    guard()
    lower = StableFace(surface)
    stats,_,_ = support(points,normals,lower,pose)
    safe = stats['valid']>=50 and stats['contact']>=18 and stats['deep']==0
    result = dict(**stats,safe=safe,keep=False,rivals=[],polished=None,reason='unsafe')
    if not safe:
        return result
    x,u = points[:512],normals[:512]
    mask = np.ones(len(x),bool)
    _,q,n = support(x,u,lower,prior)
    grid = offsets(q,n) if len(q)>=50 else []
    result['reason'] = 'insufficient'
    if not grid:
        return result
    axis = n.mean(0)
    axis /= np.linalg.norm(axis)
    grid = np.array(grid+directions(q,n))
    options = []
    for step in np.vstack((grid,grid*5/3)):
        guard()
        seed = prior.copy()
        seed[:3,3] += step
        _,_,s,_,m,_ = inspect_pose(x,u,mask,lower,seed)
        if m.sum()<50:
            continue
        seed[:3,3] += np.clip(.1-np.median(s[m]),-1.5,1.5)*axis
        score = support(x,u,lower,seed)[0]['score']
        options.append((round(score,10),seed))
    options.sort(key=lambda pair:pair[0],reverse=True)
    if len(options)>3 and options[2][0]==options[3][0]:
        result['reason'] = 'tie'
        return result
    target = polish(x,u,lower,pose,guard)
    if target is None:
        return result
    result['polished'] = support(points,normals,lower,target)[0]['score']
    for _,seed in options[:3]:
        other = polish(x,u,lower,seed,guard)
        if other is not None and displacement(points,target,other)>=2:
            guard()
            result['rivals'].append(support(points,normals,lower,other)[0]['score'])
    if result['rivals']:
        result['keep'] = max(result['rivals'])<.98*result['polished']
        result['reason'] = 'keep' if result['keep'] else 'conflict'
    return result
