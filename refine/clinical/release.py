"""E008. One bounded step to relieve concentrated compression after T-007."""
import numpy as np
from scipy.spatial.transform import Rotation
from bitedata.refine import apply
from .baseline import predict, rigid
from .support import inspect_pose, footprint


def supported(stats):
    return (stats['valid'] >= 100 and stats['contact'] >= 18
            and stats['spread1'] >= 6 and stats['spread2'] >= .8
            and stats['neg_rms'] <= .006 and .015 <= stats['p05'] <= .28)


def release_step(q, signed, normal, valid):
    """Solve for rotation (radians) about the upper centroid and shift (mm)."""
    active = valid & (signed < .12)
    if active.sum() < 6:
        return np.eye(4)
    center = q.mean(0)
    x = q[active] - center
    n = normal[active]
    # Hinge residuals are capped to limit the influence of suspect normals.
    target = np.minimum(.12-signed[active], .3)
    jac = np.column_stack([np.cross(x,n), n])
    damping = np.diag([20.**2]*3 + [1.]*3) * (.08*len(x))
    delta = np.linalg.solve(jac.T@jac + damping, jac.T@target)
    # Rigid motion of every input point is bounded by radius*angle + translation.
    radius = np.linalg.norm(q-center,axis=1).max()
    bound = radius*np.linalg.norm(delta[:3]) + np.linalg.norm(delta[3:])
    delta *= .25 / max(.25, bound)
    step = np.eye(4)
    step[:3,:3] = Rotation.from_rotvec(delta[:3]).as_matrix()
    step[:3,3] = center - step[:3,:3]@center + delta[3:]
    return step


def refine_pose(up, low, un, ln, mask, lower, initial):
    """Geometry and the initial transform only. No evaluator, ID or GT handles."""
    if not rigid(initial):
        return initial.copy(), dict(reason='invalid_initial', retry=True)
    first = footprint(*inspect_pose(up,un,mask,lower,initial))
    if supported(first):
        return initial.copy(), dict(action='keep', first=first)
    proposal, info = predict(up,low,ln,initial)
    if 'reason' in info:
        return initial.copy(), dict(reason=info['reason'], retry=True)
    log = dict(action='baseline', first=first)
    if first['valid'] < 100 or first['neg_rms'] > .23:
        return proposal,log
    diff = apply(proposal,up) - apply(initial,up)
    if np.sqrt(np.mean((diff**2).sum(1))) > 2.5:
        return proposal,log
    surface = inspect_pose(up,un,mask,lower,proposal)
    current = footprint(*surface)
    log['proposal'] = current
    if current['valid'] < 100 or current['contact'] < 18 or current['p05'] >= .12:
        return proposal, log
    q, _, s, n, m, _ = surface
    result = release_step(q,s,n,m) @ proposal
    if not rigid(result):
        return proposal,log
    # Require improvement in the linearization's frame before accepting a step.
    new_s = s[m] + ((apply(result,up)[m]-q[m])*n[m]).sum(1)
    def loss(v):
        return np.square(np.maximum(.12-v,0)).mean()
    if loss(new_s) >= loss(s[m]) or np.sum(new_s<-.5) > np.sum(s[m]<-.5):
        return proposal,log
    log['action'] = 'release'
    return result,log
