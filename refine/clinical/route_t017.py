"""E021. Choose exactly one correction from observable geometry."""
from math import isfinite


def branch(first, old):
    for row in (first,old):
        if any(not isfinite(row[k]) or row[k]<0 for k in
               ('valid','contact_mm2','depth_mm','suspected_mm2')):
            return 'keep'
    if old['valid']<100:
        if first['valid']<100 and max(old['contact_mm2'],first['contact_mm2'])<=5:
            return 'bounded'
    elif old['contact_mm2']<50 and first['depth_mm']>=1.5 and first['suspected_mm2']>=10:
        return 'strong'
    return 'keep'


def propose(mesh,low,normals,initial,previous):
    from .strong_t017 import propose as strong
    from .bounded_t017 import propose as bounded
    mode = branch(mesh.evaluate(initial)[0],mesh.evaluate(previous)[0])
    if mode=='keep':
        return previous,dict(action='unchanged')
    return (strong if mode=='strong' else bounded)(mesh,low,normals,initial,previous)
