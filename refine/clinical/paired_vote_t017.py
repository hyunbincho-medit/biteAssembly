"""E049. Compare E045 and paired visibility on the same post-E038 samples."""
import numpy as np
from bitedata.refine import apply
from .rigid_vote_t017 import decide,refine,StableFace
from .replicate_t017 import sample
from .surface import topology,Surface
from .conflict_t017 import eligible
from .replace_t017 import replace
from .overlap_t017 import compare,stronger


def predict(mesh,initial,upper,lower,i,prior,pose,guard,seed=4105):
    guard()
    tri,_,good,_ = topology(*upper)
    sparse = dict(action='sparse',paired='rollback')
    if not good.any():
        return prior,prior,dict(sparse,n=0)
    x,u = sample(tri,good,[seed,i],8192)
    surf = StableFace(Surface(*lower))
    near = np.zeros(len(x),bool)
    for q in (prior,pose):
        guard()
        near |= surf.closest(apply(q,x))[0]<=2
    j = np.flatnonzero(near)[:2048]
    if len(j)<50:
        return prior,prior,dict(sparse,n=len(j))
    x,u = x[j],u[j]
    args = x,u,surf,pose,prior,guard
    vote = decide(*args)
    info = dict(vote=vote,n=len(j),action='rejected',paired='rollback')
    if vote['keep']:
        return pose,pose,dict(info,action='keep',paired='keep')
    accepted = vote['first']['keep']
    if not accepted and not eligible(vote['first']):
        return prior,prior,info
    proposed,details = replace(mesh,initial,*args)
    if accepted:
        info.update(details)
    else:
        info['conflict'] = details
    base = proposed if accepted else prior
    if details['action']!='replace':
        return base,prior,info
    target = refine(x[:512],u[:512],surf,pose,guard)
    if target is None:
        raise ValueError('inconsistent refinement')
    rows = compare(x,u,surf,target,proposed,guard)
    info['shared'] = rows
    if stronger(rows,'winner'):
        return base,proposed,dict(info,paired='replace')
    if accepted and stronger(rows,'target'):
        return base,pose,dict(info,paired='keep')
    return base,prior,info
