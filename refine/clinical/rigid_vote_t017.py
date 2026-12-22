"""E044. Compare challenge poses with identical bounded rigid refinement."""
import numpy as np
from scipy.spatial.transform import Rotation
from .phase_t017 import search, inspect_pose, support, StableFace, displacement
from .replicate_t017 import challenge


def bounded(v,limit):
    return v*(limit/max(limit,np.linalg.norm(v)))


def refine(x,u,lower,seed,guard):
    pose = seed.copy()
    pivot = x.mean(0)
    radius = np.sqrt(np.mean(np.sum((x-pivot)**2,axis=1)))
    if radius<1.e-8:
        return None
    start = seed[:3,:3]@pivot + seed[:3,3]
    for _ in range(6):
        guard()
        q,_,s,n,m,_ = inspect_pose(x,u,np.ones(len(x),bool),lower,pose)
        if m.sum()<50:
            return None
        center = pose[:3,:3]@pivot + pose[:3,3]
        a = np.column_stack((np.cross(q[m]-center,n[m])/radius,n[m]))
        step = np.linalg.solve(a.T@a + .01*len(a)*np.eye(6),a.T@(.1-s[m]))
        w = bounded(step[:3]/radius,np.deg2rad(1.))
        rel = Rotation.from_rotvec(w).as_matrix()@pose[:3,:3]@seed[:3,:3].T
        total = bounded(Rotation.from_matrix(rel).as_rotvec(),np.deg2rad(3.))
        pose[:3,:3] = Rotation.from_rotvec(total).as_matrix()@seed[:3,:3]
        shift = bounded(center-start+bounded(step[3:],.6),1.5)
        pose[:3,3] = start+shift-pose[:3,:3]@pivot
        if np.linalg.norm(step)<1.e-4:
            break
    return pose


def audit(points,normals,surface,pose,prior,guard,limit=3):
    guard()
    lower = StableFace(surface)
    x,u = points[:512],normals[:512]
    target = refine(x,u,lower,pose,guard)
    out = dict(keep=False,target=None,grids=[])
    if target is None:
        return out
    out['target'] = support(points,normals,lower,target)[0]['score']
    for phase in (0,15):
        options = search(x,u,lower,prior,phase,guard)
        if len(options)>limit and options[limit-1][0]==options[limit][0]:
            return out
        trials = []
        out['grids'].append(trials)
        for value,seed in options[:limit]:
            other = refine(x,u,lower,seed,guard)
            if other is None:
                trials.append(None)
                continue
            guard()
            d = displacement(points,target,other)
            score = support(points,normals,lower,other)[0]['score']
            trials.append(dict(initial=value,distance=d,score=score))
    far = [[t['score'] for t in group if t and t['distance']>=2] for group in out['grids']]
    out['keep'] = all(v and max(v)<.98*out['target'] for v in far)
    return out


def decide(points,normals,surface,pose,prior,guard):
    args = points,normals,surface,pose,prior,guard
    base = challenge(*args)
    extra = audit(*args) if base['keep'] else None
    return dict(first=base,extra=extra,keep=bool(extra and extra['keep']))
