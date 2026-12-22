"""E015. Try a wider search only for two weakly supported poses."""
import numpy as np
from .motion_guard import rigid
from .anchor_t017 import rotation_angle

WIDE = dict(band=7., sigma0=3., sigma=.7, lam_t=.001, lam_r=1., iters=45)


def sparse(stats):
    return (0 <= stats['valid'] < 100 and 0 <= stats['contact_mm2'] <= 5)


def choose(mesh, initial, previous, candidate):
    if not rigid(initial) or not rigid(previous):
        raise ValueError('nonrigid input')
    if not rigid(candidate) or rotation_angle(initial,candidate) > 12:
        return previous,dict(action='rotation')
    delta = (mesh.up @ (candidate[:3,:3]-initial[:3,:3]).T
             + candidate[:3,3]-initial[:3,3])
    motion = float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
    if not np.isfinite(motion) or motion > 8:
        return previous,dict(action='motion')
    baseline,_,_ = mesh.evaluate(previous)
    current,contact,_ = mesh.evaluate(candidate)
    if current['valid'] < 100 or contact.sum() < 18 or current['contact_mm2'] <= 5:
        action = 'unsupported'
    elif (current['suspected_mm2'] > baseline['suspected_mm2']
          or current['depth_mm'] > baseline['depth_mm']):
        action = 'penetration'
    else:
        action = 'recapture'
    return (candidate if action=='recapture' else previous),dict(action=action,motion=motion)


def propose(mesh, low, normals, initial, previous):
    from bitedata.refine import refine
    if not rigid(initial) or not rigid(previous):
        raise ValueError('nonrigid input')
    if not all(sparse(mesh.evaluate(p)[0]) for p in (initial,previous)):
        return previous,dict(action='unchanged')
    lengths = np.linalg.norm(normals,axis=1,keepdims=True)
    if not np.isfinite(lengths).all() or (lengths<=0).any():
        return previous,dict(action='invalid_normals')
    candidate,_ = refine(mesh.up,low,normals/lengths,initial,**WIDE)
    return choose(mesh,initial,previous,candidate)
