"""E047. Only for an E041 conflict. Other E045 decisions stay untouched."""
import numpy as np
from bitedata.refine import apply
from .surface import Surface, topology
from .replicate_t017 import challenge, sample, StableFace
from .replace_t017 import replace


def eligible(vote):
    return (vote['reason']=='conflict' and vote['safe'] and not vote['keep']
            and not vote['margin'] and bool(vote['rivals']))


def predict(mesh,initial,upper,lower,i,prior,pose,guard,seed=4105):
    """Recheck eligibility from geometry alone before any replacement."""
    guard()
    tri,_,good,_ = topology(*upper)
    if not good.any():
        raise ValueError('missing surface')
    x,u = sample(tri,good,[seed,i],8192)
    target = StableFace(Surface(*lower))
    near = np.zeros(len(x),bool)
    for q in (prior,pose):
        guard()
        near |= target.closest(apply(q,x))[0]<=2
    j = np.flatnonzero(near)[:2048]
    if len(j)<50:
        raise ValueError('missing support')
    args = x[j],u[j],target,pose,prior,guard
    vote = challenge(*args)
    if not eligible(vote):
        raise ValueError('expected E041 conflict')
    result,info = replace(mesh,initial,*args)
    return result,dict(**info,n=len(j),vote=vote)
