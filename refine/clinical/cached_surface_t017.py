"""Candidate E028. Keep at most four exact queries for a single invocation."""
from copy import copy
import numpy as np


class CachedSurface:
    def __init__(self,surface):
        self._source = surface
        self._entries = []
        self.hits = self.misses = 0
        self.tri,self.n,self.good = surface.tri,surface.n,surface.good

    def closest(self,points):
        for i,(p,d,j) in enumerate(self._entries):
            if p.dtype==points.dtype and np.array_equal(points,p):
                self.hits += 1
                self._entries.insert(0,self._entries.pop(i))
                return d.copy(),j.copy()
        self.misses += 1
        d,j = self._source.closest(points)
        self._entries.insert(0,(points.copy(),d.copy(),j.copy()))
        del self._entries[4:]
        return d,j


def refine_pose(mesh,low,ln,initial,guard):
    from .fast_live_t017 import refine_pose as fast
    local = copy(mesh)
    local.lower = CachedSurface(mesh.lower)
    a,b,info = fast(local,low,ln,initial,guard)
    return a,b,dict(info,hits=local.lower.hits,misses=local.lower.misses)
