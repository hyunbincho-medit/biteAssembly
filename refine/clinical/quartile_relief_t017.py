"""E085. For a rejected closure step, try clearing the lower gap quartile."""
from copy import copy
import numpy as np
from bitedata.refine import apply
from . import closure_relief_t017 as first


def propose(m,upper,lower,q,guard):
    pose,action = first.propose(m,upper,lower,q,guard)
    if action!='reverse':
        return pose,action
    guard()
    hit, = first.warnings(upper,lower,q,guard)
    obj = copy(m)
    obj.lower = first.StableFace(m.lower)
    _,c,v = obj.evaluate(q)
    x = apply(q,m.up[v])
    _,idx = obj.lower.closest(x)
    n = obj.lower.n[idx]
    step = first.direction(x,obj.lower.tri[idx],n,hit)
    if step is None:
        return {},'reverse'
    size = np.linalg.norm(step)
    axis = step/size
    weights = n@axis
    aligned = weights>=.65
    signed = np.einsum('ij,ij->i',x-obj.lower.tri[idx,0],n)
    correction = -np.quantile(signed[aligned]/weights[aligned],.25)
    if correction<=size+1e-9 or correction>.4:
        return {},'reverse'
    p = q.copy()
    p[:3,3] += correction*axis
    if not first.rigid(p) or first.displacement(m.up,p,q)>.4:
        return {},'reverse'
    guard()
    stats,a,b = obj.evaluate(p)
    if stats['depth_mm'] or (a&c).sum()<.6*c.sum() or (b&v).sum()<.95*v.sum():
        return {},'reverse'
    depth = first.audit_vertex(first.StableFace(first.Surface(*upper)),p,hit[0])
    if depth is None or depth>.5:
        return {},'reverse'
    rev = first.screen(upper,lower,p,guard)
    if rev['valid'] and not rev['deep'] and not rev['oblique']:
        return dict(selected=p),'quartile'
    return {},'reverse'
