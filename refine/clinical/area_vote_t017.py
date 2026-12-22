"""E039. Challenge a pose using fresh area samples and exact triangle distances."""
import numpy as np
from .interleave_t017 import directions, offsets
from .support import inspect_pose


def sample(tri, good, seed=3901, count=2048):
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    weight = np.linalg.norm(cross, axis=1)
    ids = np.flatnonzero(good & (weight > 1e-12))
    if not len(ids) or not np.isfinite(weight).all() or count <= 0:
        raise ValueError('invalid sampling surface')
    rng = np.random.default_rng(seed)
    j = rng.choice(ids, count, p=weight[ids]/weight[ids].sum())
    a, b = rng.random((2, count))
    r = np.sqrt(a)
    bary = np.stack((1-r, r*(1-b), r*b), axis=1)
    return np.einsum('ij,ijk->ik', bary, tri[j]), cross[j]/weight[j, None]


def support(points, normals, lower, pose):
    q, d, signed, n, valid, _ = inspect_pose(
        points, normals, np.ones(len(points), bool), lower, pose)
    cos = ((normals[valid] @ pose[:3, :3].T)*n[valid]).sum(1)
    score = (cos**4 * np.exp(-.5*((signed[valid]-.1)/.2)**2)).sum()/len(q)
    stats = dict(score=float(score), valid=int(valid.sum()),
                 contact=int((d[valid]<=.3).sum()), deep=int((signed[valid]<-.5).sum()))
    return stats, q[valid], n[valid]


def challenge(points, normals, lower, pose, guard):
    guard()
    stats, q, n = support(points, normals, lower, pose)
    safe = stats['valid']>=50 and stats['contact']>=18 and stats['deep']==0
    grid = offsets(q, n) if stats['valid']>=50 else []
    scores = []
    if grid:
        grid = np.array(grid+directions(q, n))
        for step in np.vstack((grid, grid*5/3)):
            guard()
            other = pose.copy()
            other[:3, 3] += step
            scores.append(support(points, normals, lower, other)[0]['score'])
    win = len(scores)==24 and stats['score']>1.1*max(scores)
    return dict(**stats, safe=safe, rivals=scores, keep=safe and win)
