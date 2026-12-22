"""E043. A second grid can veto an E041 decision but never create one."""
from .replicate_t017 import challenge as replicate
from .phase_t017 import challenge as shifted


def decide(points,normals,lower,pose,prior,guard):
    args = points,normals,lower,pose,prior,guard
    base = replicate(*args)
    other = shifted(*args) if base['keep'] else None
    return dict(first=base,second=other,base=base['keep'],
                both=bool(other and other['keep']),veto=bool(other and other['margin']))
