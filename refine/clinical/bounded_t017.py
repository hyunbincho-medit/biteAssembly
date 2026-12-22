"""E020. Bound recapture by displacement from the initial pose."""
from math import isfinite


def allowed(motion):
    return isfinite(motion) and 0. <= motion <= 6.


def propose(mesh,low,normals,initial,previous):
    from .recapture_t017 import propose as wide
    pose,info = wide(mesh,low,normals,initial,previous)
    if info['action']=='recapture' and not allowed(info['motion']):
        return previous,dict(info,action='bounded')
    return pose,info
