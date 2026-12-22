"""E082. Contact-preserving steps with an explicit linearized RMS motion budget."""
from copy import copy
import numpy as np
from bitedata.refine import apply
from .relieve_t017 import linear_system, move, warnings, StableFace, Surface, rigid
from .guarded_relief_t017 import assess, audit_vertex, screen, displacement


def constrained(cost,h,row,delta,budget):
    """Return the minimum-cost feasible step and its motion multiplier."""
    def step(a):
        v = np.linalg.solve(a,row)
        return v*(delta/(row@v))

    def inside(v):
        return v@h@v <= budget**2

    if not inside(step(h)):
        return None
    free = step(cost)
    if inside(free):
        return free,0.
    lo,hi = 0.,1.
    while not inside(step(cost+hi*h)):
        hi *= 2
        if hi>2**40:
            return None
    for _ in range(48):
        mid = (lo+hi)/2
        if inside(step(cost+mid*h)):
            hi = mid
        else:
            lo = mid
    return step(cost+hi*h),hi


def options(m,q,c,hit):
    x = apply(q,m.up)
    center,h,row,delta = linear_system(x,hit)
    faces = m.lower.closest(x[c])[1]
    n = m.lower.n[faces]
    j = np.column_stack((n,np.cross(x[c]-center,n)))
    cost = j.T@j/len(j)+.03*h
    least = delta**2/(row@np.linalg.solve(h,row))
    if least>=.4**2:
        return
    for fraction in (.25,1.):
        cap = np.sqrt(least+fraction*(.4**2-least))
        answer = constrained(cost,h,row,delta,cap)
        # Free solution is already covered by E078.
        if answer is None or not answer[1]:
            break
        yield move(q,center,answer[0])


def fallback(m,upper,lower,q,guard):
    guard()
    hits = warnings(upper,lower,q,guard)
    if len(hits)!=1:
        return {}
    local = copy(m)
    local.lower = StableFace(m.lower)
    _,c,v = local.evaluate(q)
    if c.sum()<18:
        return {}
    surf = StableFace(Surface(*upper))
    for p in options(local,q,c,hits[0]):
        guard()
        if not rigid(p) or displacement(m.up,p,q)>.4:
            continue
        stats,a,b = local.evaluate(p)
        if stats['depth_mm'] or (a&c).sum()<.6*c.sum() or (b&v).sum()<.95*v.sum():
            continue
        apex = audit_vertex(surf,p,hits[0][0])
        if apex is None or apex>.5:
            continue
        rev = screen(upper,lower,p,guard)
        if rev['valid'] and not rev['deep'] and not rev['oblique']:
            return {'selected':p}
    return {}


def propose(m,upper,lower,q,guard):
    old,action = assess(m,upper,lower,q,guard)
    if action!='review':
        return old,action
    pose = fallback(m,upper,lower,q,guard)
    return pose,'budget' if pose else 'review'
