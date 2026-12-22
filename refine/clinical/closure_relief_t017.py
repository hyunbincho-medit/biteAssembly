"""E083. Allow single-warning translation only under broad negative signed gaps."""
from copy import copy
import numpy as np
from bitedata.refine import apply
from .guarded_relief_t017 import (warnings, StableFace, Surface, rigid, audit_vertex,
                                  screen, displacement)


def direction(points,tri,normals,hit):
    """Estimate closure from a robust signed offset, with a half-space constraint."""
    gap = np.einsum('ij,ij->i',points-tri[:,0],normals)
    axis = normals.mean(0)
    length = np.linalg.norm(axis)
    if length<.65 or np.mean(gap<0)<.65 or np.median(gap)>-.05:
        return None
    axis /= length
    alignment = axis@hit[1]
    if alignment<.65:
        return None
    scale = normals@axis
    aligned = scale>=.65
    if aligned.sum()<max(18,.65*len(scale)):
        return None
    delta = max(np.median(-gap[aligned]/scale[aligned]),(hit[2]-.46)/alignment)
    if delta<=0 or delta>.4:
        return None
    return axis*delta


def propose(m,upper,lower,q,guard):
    guard()
    hits = warnings(upper,lower,q,guard)
    if len(hits)!=1:
        return {},'multiple' if hits else 'no_single'
    obj = copy(m)
    obj.lower = StableFace(m.lower)
    _,c,v = obj.evaluate(q)
    if c.sum()<18 or v.sum()<50:
        return {},'sparse'
    points = apply(q,m.up[v])
    _,idx = obj.lower.closest(points)
    t = direction(points,obj.lower.tri[idx],obj.lower.n[idx],hits[0])
    if t is None:
        return {},'unsupported'
    p = q.copy()
    p[:3,3] += t
    if not rigid(p) or displacement(m.up,p,q)>.4:
        return {},'limit'
    guard()
    stats,a,b = obj.evaluate(p)
    if stats['depth_mm'] or (a&c).sum()<.6*c.sum() or (b&v).sum()<.95*v.sum():
        return {},'forward'
    apex = audit_vertex(StableFace(Surface(*upper)),p,hits[0][0])
    if apex is None or apex>.5:
        return {},'apex'
    check = screen(upper,lower,p,guard)
    if not check['valid'] or check['deep'] or check['oblique']:
        return {},'reverse'
    return dict(selected=p),'shift'
