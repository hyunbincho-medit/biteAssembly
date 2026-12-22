"""E042. Check tangent search sensitivity without changing the E041 pose."""
import numpy as np
from .replicate_t017 import (support, offsets, directions, inspect_pose, polish,
                             displacement, StableFace)


def rotate(grid, axis, degrees):
    if not degrees:
        return grid
    a = np.deg2rad(degrees)
    return (grid*np.cos(a) + np.cross(axis,grid)*np.sin(a)
            + np.outer(grid@axis,axis)*(1-np.cos(a)))


def search(x, u, lower, prior, degrees, guard):
    _,q,n = support(x,u,lower,prior)
    grid = offsets(q,n) if len(q)>=50 else []
    if not grid:
        return []
    axis = n.mean(0)
    axis /= np.linalg.norm(axis)
    grid = rotate(np.array(grid+directions(q,n)),axis,degrees)
    options = []
    for step in np.vstack((grid,grid*5/3)):
        guard()
        seed = prior.copy()
        seed[:3,3] += step
        _,_,s,_,m,_ = inspect_pose(x,u,np.ones(len(x),bool),lower,seed)
        if m.sum()<50:
            continue
        seed[:3,3] += np.clip(.1-np.median(s[m]),-1.5,1.5)*axis
        score = support(x,u,lower,seed)[0]['score']
        options.append((round(score,10),seed))
    return sorted(options,key=lambda p:p[0],reverse=True)


def challenge(points,normals,surface,pose,prior,guard,degrees=15,limit=3):
    guard()
    lower = StableFace(surface)
    stats = support(points,normals,lower,pose)[0]
    safe = stats['valid']>=50 and stats['contact']>=18 and stats['deep']==0
    result = dict(**stats,safe=safe,keep=False,margin=False,near=[],rivals=[],
                  polished=None,reason='unsafe',trials=[])
    if not safe:
        return result
    x,u = points[:512],normals[:512]
    options = search(x,u,lower,prior,degrees,guard)
    result['reason'] = 'insufficient'
    if not options:
        return result
    if len(options)>limit and options[limit-1][0]==options[limit][0]:
        result['reason'] = 'tie'
        return result
    target = polish(x,u,lower,pose,guard)
    if target is None:
        return result
    result['polished'] = support(points,normals,lower,target)[0]['score']
    for initial,seed in options[:limit]:
        other = polish(x,u,lower,seed,guard)
        trial = dict(initial=initial,distance=None,score=None)
        result['trials'].append(trial)
        if other is None:
            continue
        guard()
        d = displacement(points,target,other)
        score = support(points,normals,lower,other)[0]['score']
        trial.update(distance=d,score=score)
        if d<2:
            result['near'].append(d)
        else:
            result['rivals'].append(score)
    if result['rivals']:
        result['margin'] = max(result['rivals'])<.98*result['polished']
        result['keep'] = result['margin'] and bool(result['near'])
        result['reason'] = ('conflict' if not result['margin'] else
                            'keep' if result['keep'] else 'unsupported')
    return result
