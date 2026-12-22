"""E057: combine two directional tests only for otherwise unobservable losses."""
from .rim_t017 import classify as arc
from .patch_rim_t017 import classify as area


def classify(mesh,lower,pose,lost,guard):
    a = arc(mesh,lower,pose,lost,guard)
    if (lost&~a).any():
        a |= area(mesh,lower,pose,lost&~a,guard)
    return a
