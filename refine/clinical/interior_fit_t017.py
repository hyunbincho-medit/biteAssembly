"""E090. Fit a regularized rigid correction away from open scan rims.

Keep original full-sample safety checks and expose separate rim diagnostics.
No registry, reference pose, case labels or injected apex in the fit.
"""
from copy import copy
import numpy as np
from bitedata.refine import apply
from . import closure_relief_t017 as prior
from .relieve_t017 import linear_system,move
from .rim_cone_t017 import boundary


def solve(x,n,g,center,h,row,delta):
    jac = np.column_stack([n,np.cross(x-center,n)])
    y = .05-g
    step = np.zeros(6)
    for _ in range(4):
        w = .08/np.maximum(.08,np.abs(jac@step-y))
        a = jac.T@(w[:,None]*jac)/w.sum()+.03*h
        step = np.linalg.solve(a,jac.T@(w*y)/w.sum())
        if row@step<delta:
            v = np.linalg.solve(a,row)
            step += v*((delta-row@step)/(row@v))
    return step


def propose(m,upper,lower,q,guard):
    guard()
    hits = prior.warnings(upper,lower,q,guard)
    if len(hits)!=1:
        return {},'multiple' if hits else 'no_single'
    obj = copy(m)
    obj.lower = prior.StableFace(m.lower)
    _,c,v = obj.evaluate(q)
    if c.sum()<18 or v.sum()<50:
        return {},'sparse'
    x = apply(q,m.up)
    d,j = obj.lower.closest(x[v])
    f = lower[1]
    rim = list(boundary(f))
    keep = (d<=.6)&~np.isin(f[j],rim).any(1)
    if keep.sum()<max(50,.65*v.sum()):
        return {},'sparse'
    a = x[v][keep]
    face = j[keep]
    t,n = obj.lower.tri[face],obj.lower.n[face]
    gap = ((a-t[:,0])*n).sum(1)
    if np.mean(gap<0)<.65 or np.median(gap)>-.05 or np.linalg.norm(n.mean(0))<.65:
        return {},'unsupported'
    center,h,row,delta = linear_system(x,hits[0])
    step = solve(a,n,gap,center,h,row,delta)
    p = move(q,center,step)
    if not prior.rigid(p) or prior.displacement(m.up,p,q)>.4:
        return {},'limit'
    guard()
    stats,after,valid = obj.evaluate(p)
    if stats['depth_mm'] or (after&c).sum()<.6*c.sum() or (valid&v).sum()<.95*v.sum():
        return {},'forward'
    depth = prior.audit_vertex(prior.StableFace(prior.Surface(*upper)),p,hits[0][0])
    if depth is None or depth>.5:
        return {},'apex'
    rev = prior.screen(upper,lower,p,guard)
    if not rev['valid'] or rev['deep'] or rev['oblique']:
        return {},'reverse'
    return dict(selected=p),'fit'
