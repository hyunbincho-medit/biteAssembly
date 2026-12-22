"""E023. Shorten a correction about the upper centroid to remove new penetration."""
import numpy as np
from .motion_guard import rigid
from .anchor_t017 import rotation_angle

STEPS = (.9375,.875,.75,.5)


def eligible(first,last):
    return (first['valid']>=100 and first['contact_mm2']>0 and first['suspected_mm2']==0
            and last['suspected_mm2']>0 and last['contact_mm2']>0)


def interpolate(start,end,center,f):
    if not (0<f<1 and center.shape==(3,) and np.isfinite(center).all()
            and rotation_angle(start,end)<90):
        raise ValueError('invalid blend')
    mix = (1-f)*start[:3,:]+f*end[:3,:]
    u,_,v = np.linalg.svd(mix[:,:3])
    pose = np.eye(4)
    pose[:3,:3] = u@v
    pose[:3,3] = mix[:,3]+(mix[:,:3]-pose[:3,:3])@center
    if not rigid(pose):
        raise ValueError('nonrigid blend')
    return pose


def propose(mesh,start,end,guard):
    if not rigid(start) or not rigid(end):
        raise ValueError('nonrigid input')
    first = mesh.evaluate(start)[0]
    last,mask,_ = mesh.evaluate(end)
    if not eligible(first,last):
        return end,dict(action='unchanged')
    if mask.sum()<18 or rotation_angle(start,end)>=90:
        return end,dict(action='unsupported')
    center = mesh.up.mean(0)
    clear = 0
    for f in STEPS:
        guard()
        pose = interpolate(start,end,center,f)
        s,contact,_ = mesh.evaluate(pose)
        if s['suspected_mm2']>0 or s['depth_mm']>0:
            continue
        clear += 1
        overlap = float((mask & contact).sum()/mask.sum())
        if overlap>=.7 and s['valid']>=100 and contact.sum()>=18:
            return pose,dict(action='partial',fraction=f,overlap=overlap)
    return end,dict(action='contact' if clear else 'persistent')
