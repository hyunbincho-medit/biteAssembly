"""E016. Back off excessive closure along the predicted centroid displacement."""
import numpy as np
from .motion_guard import rigid

STEPS = (.30, .15, .075)


def eligible(first, last):
    return (0 <= first['valid'] < 100
            and first['contact_mm2'] == first['suspected_mm2'] == 0
            and last['contact_mm2'] >= 100)


def propose(mesh, start, end):
    if not rigid(start) or not rigid(end):
        raise ValueError('invalid pose')
    first, _, _ = mesh.evaluate(start)
    last, old, _ = mesh.evaluate(end)
    if not eligible(first, last) or old.sum() < 18:
        return end, dict(action='support')
    delta = mesh.up @ (end[:3,:3]-start[:3,:3]).T + end[:3,3]-start[:3,3]
    motion = float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
    shift = delta.mean(0)
    length = np.linalg.norm(shift)
    if not np.isfinite(motion) or motion > 4 or length < .30:
        return end, dict(action='motion')
    for step in STEPS:
        pose = end.copy()
        pose[:3,3] -= step*shift/length
        new, contact, _ = mesh.evaluate(pose)
        overlap = float((old & contact).sum()/old.sum())
        if (overlap >= .5 and contact.sum() >= 18 and new['contact_mm2'] >= 50
                and new['suspected_mm2'] <= last['suspected_mm2']
                and new['depth_mm'] <= last['depth_mm']):
            return pose, dict(action='relax', step=step, overlap=overlap, motion=motion)
    return end, dict(action='rejected', motion=motion)
