"""E017: require dense contact at both ends of the E016 relaxation."""
from math import isfinite


def accept(action, contact_mm2):
    return action == 'relax' and isfinite(contact_mm2) and contact_mm2 >= 100.


def propose(mesh, start, end):
    from .relax_t017 import propose as relax
    pose, info = relax(mesh, start, end)
    if info['action']=='relax' and not accept('relax',mesh.evaluate(pose)[0]['contact_mm2']):
        return end,dict(info,action='density')
    return pose,info
