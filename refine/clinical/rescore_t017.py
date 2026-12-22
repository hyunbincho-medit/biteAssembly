"""E045 inference after a sealed E041 vote. No evaluation records accepted."""
import numpy as np
from bitedata.refine import apply
from .surface import Surface, topology
from .replicate_t017 import sample
from .rigid_vote_t017 import audit, StableFace
from .replace_t017 import replace


def predict(mesh,initial,upper,lower,i,prior,pose,guard,seed=4105):
    guard()
    tri,_,good,_ = topology(*upper)
    if not good.any():
        raise ValueError('invalid E041 surface')
    x,u = sample(tri,good,[seed,i],8192)
    target = StableFace(Surface(*lower))
    ds = [target.closest(apply(q,x))[0] for q in (prior,pose)]
    j = np.flatnonzero(np.minimum(*ds)<=2)[:2048]
    if len(j)<50:
        raise ValueError('invalid E041 support')
    args = x[j],u[j],target,pose,prior,guard
    extra = audit(*args)
    if extra['keep']:
        result,info = pose,dict(action='keep')
    else:
        result,info = replace(mesh,initial,*args)
    return result,dict(**info,extra=extra,n=len(j))
