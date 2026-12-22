"""E104. Reduce the outward translation to preserve every observed contact."""
import numpy as np
from .penetration_guard_t017 import inspect,step,safe


def propose(mesh,initial,pose,fraction,guard):
    guard()
    old=inspect(mesh,pose)
    def stay(reason):
        return pose,old,old,reason
    if np.allclose(initial,pose,rtol=0,atol=1e-10):
        return stay('preserved')
    if old['contact'].sum()<18:
        return stay('sparse')
    move=step(old)
    if move is None:
        return stay('unsupported')
    start=fraction(old['x'])
    for div in (1,2,4,8):
        guard()
        if np.linalg.norm(move)/div<.01:
            continue
        candidate=pose.copy()
        candidate[:3,3]+=move/div
        after=inspect(mesh,candidate)
        if (old['contact']&~after['contact']).any() or not safe(old,after):
            continue
        if fraction(after['x'])<=start:
            return candidate,old,after,'released'
    return stay('rollback')
