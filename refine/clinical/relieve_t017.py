"""E075. Rigid proposals from an isolated reverse warning in the lower frame."""
import numpy as np
from scipy.spatial.transform import Rotation
from bitedata.refine import apply
from .aligned_depth_t017 import vertices, StableFace, Surface, rigid


def warnings(upper, lower, pose, guard):
    guard()
    if not rigid(pose):
        raise ValueError('nonrigid')
    surf = StableFace(Surface(*upper))
    x, normal = vertices(*lower)
    result = []
    inv = np.linalg.inv(pose)
    for start in range(0, len(x), 4096):
        guard()
        sl = slice(start, start+4096)
        p = apply(inv, x[sl])
        d, j = surf.closest(p)
        n = surf.n[j]
        depth = ((surf.tri[j, 0]-p)*n).sum(1)
        facing = ((normal[sl]@pose[:3, :3])*n).sum(1) <= -.5
        active = surf.good[j] & facing & (d <= 2) & (depth > .5)
        for i in np.flatnonzero(active & (depth >= np.sqrt(.5)*d)):
            result.append((x[sl][i], -pose[:3, :3]@n[i], float(depth[i])))
    return result


def linear_system(points, warning):
    """Minimize mean squared motion under one linearized clearance constraint."""
    x, normal, depth = warning
    center = points.mean(0)
    rel = points-center
    cov = rel.T@rel/len(rel)
    h = np.eye(6)
    h[3:, 3:] = np.eye(3)*(np.trace(cov)+1.e-6)-cov
    row = np.r_[normal, np.cross(x-center, normal)]
    return center, h, row, depth-.46


def move(pose, center, step):
    r = Rotation.from_rotvec(step[3:]).as_matrix()
    q = pose.copy()
    q[:3, :3] = r@pose[:3, :3]
    q[:3, 3] = center+r@(pose[:3, 3]-center)+step[:3]
    return q


def proposals(points, pose, warning):
    c, h, row, delta = linear_system(apply(pose, points), warning)
    v = np.linalg.solve(h, row)
    return dict(shift=move(pose, c, np.r_[delta*row[:3], np.zeros(3)]),
                twist=move(pose, c, delta*v/(row@v)))
