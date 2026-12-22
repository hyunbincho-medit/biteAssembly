"""E078. Propose only a bounded rigid motion that retains observed contacts."""
from copy import copy
import numpy as np
from bitedata.refine import apply
from .aligned_depth_t017 import screen
from .contact_relief_t017 import compare
from .normal_rank_t017 import displacement
from .relieve_t017 import warnings, StableFace, Surface, rigid


def audit_vertex(surf, p, x):
    point = apply(np.linalg.inv(p), x[None,:])
    d,j = surf.closest(point)
    if not surf.good[j[0]] or d[0]>2:
        return None
    return float((surf.tri[j[0],0]-point[0])@surf.n[j[0]])


def assess(m,upper,lower,q,guard):
    guard()
    local = copy(m)
    local.lower = StableFace(m.lower)
    hits = warnings(upper,lower,q,guard)
    if len(hits)!=1:
        return {}, 'multiple' if hits else 'no_single'
    _,contact,valid = local.evaluate(q)
    if contact.sum()<18:
        return {}, 'sparse'
    proposals = compare(local,q,hits[0])
    surf = StableFace(Surface(*upper))
    feasible = []
    for name in ('twist','contact'):
        guard()
        p = proposals[name]
        drift = displacement(m.up,p,q)
        if not rigid(p) or drift>.4:
            continue
        stats,c,v = local.evaluate(p)
        retained = (c&contact).sum()/contact.sum()
        if stats['depth_mm'] or retained<.6 or (valid&v).sum()<.95*valid.sum():
            continue
        depth = audit_vertex(surf,p,hits[0][0])
        if depth is None or depth>.5:
            continue
        audit = screen(upper,lower,p,guard)
        if not audit['valid'] or audit['deep'] or audit['oblique']:
            continue
        feasible.append((round(drift,9),name))
    if not feasible:
        return {}, 'review'
    choice = min(feasible)[1]
    return {'selected':proposals[choice]}, choice
