"""Geometric rotation damping about the predicted contact centroid, in mm."""
import numpy as np
from .motion_guard import rigid


def rotation_angle(start, end):
    if not rigid(start) or not rigid(end):
        raise ValueError("invalid pose")
    return float(np.degrees(np.arccos(np.clip(
        (np.trace(end[:3,:3] @ start[:3,:3].T)-1)/2,-1,1))))


def eligible(first, motion, angle):
    return (first.get('valid',0) >= 100 and first['neg_rms'] <= .05
            and motion >= 1 and 2 <= angle < 90)


def damp(start, end, anchor):
    """Polar factor of R0+R1 gives the shortest geodesic midpoint."""
    if rotation_angle(start,end) >= 90 or anchor.shape != (3,) or not np.isfinite(anchor).all():
        raise ValueError("invalid rotation or anchor")
    u,_,vt = np.linalg.svd(start[:3,:3]+end[:3,:3])
    result = np.eye(4)
    result[:3,:3] = u @ vt
    result[:3,3] = end[:3,3] + (end[:3,:3]-result[:3,:3]) @ anchor
    if not rigid(result):
        raise ValueError("invalid damped pose")
    return result


def propose(mesh, start, end, first, motion):
    angle = rotation_angle(start,end)
    info = dict(angle=angle,action='unchanged')
    if not eligible(first,motion,angle):
        return end,info
    before,contact,_ = mesh.evaluate(end)
    if contact.sum() < 18:
        return end,dict(info,action='sparse')
    pose = damp(start,end,mesh.up[contact].mean(0))
    delta = mesh.up @ (pose[:3,:3]-start[:3,:3]).T + pose[:3,3]-start[:3,3]
    distance = float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
    if distance >= motion:
        return end,dict(info,action='motion')
    after,new,_ = mesh.evaluate(pose)
    overlap = float((contact & new).sum()/contact.sum())
    if after['suspected_mm2'] > before['suspected_mm2'] or after['depth_mm'] > before['depth_mm']:
        action = 'penetration'
    elif overlap < .7:
        action = 'contact'
    else:
        action = 'damp'
    return (pose if action=='damp' else end),dict(info,action=action,overlap=overlap,motion=distance)
