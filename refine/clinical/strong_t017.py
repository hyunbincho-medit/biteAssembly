"""E019. Use the E018 translation search only with broad contact support."""
from math import isfinite


def supported(area):
    return isfinite(area) and area>=100.


def propose(mesh,low,ln,initial,previous):
    from .tangent_t017 import propose as tangent
    pose,info = tangent(mesh,low,ln,initial,previous)
    if info['action']=='tangent' and not supported(mesh.evaluate(pose)[0]['contact_mm2']):
        return previous,dict(info,action='weak')
    return pose,info
