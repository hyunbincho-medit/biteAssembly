"""E086. Deterministic forward depth veto on valid upper faces in bounded batches."""
import numpy as np
from bitedata.refine import apply
from .surface import topology,Surface
from .stable_face_t017 import StableFace
from .baseline import rigid

NODES = np.array([[1/3]*3,[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]])


def inspect(upper,lower,q,guard):
    guard()
    if not rigid(q):
        raise ValueError('pose')
    tri,n,good,_ = topology(*upper)
    surface = StableFace(Surface(*lower))
    stats = np.zeros((4,3),dtype=np.int64)
    maximum = np.zeros(4)
    for start in range(0,len(tri),1024):
        guard()
        chunk = slice(start,start+1024)
        valid = good[chunk]
        if not valid.any():
            continue
        x = apply(q,(NODES@tri[chunk][valid]).reshape(-1,3))
        d,j = surface.closest(x)
        lower_n = surface.n[j]
        up_n = np.repeat(n[chunk][valid]@q[:3,:3].T,4,axis=0)
        facing = np.einsum('ij,ij->i',up_n,lower_n)<=-.5
        use = (d<=2)&surface.good[j]&facing
        depth = np.einsum('ij,ij->i',surface.tri[j,0]-x,lower_n)
        deep = use&(depth>.5)
        oblique = deep&(depth<np.sqrt(.5)*d)
        for i,mask in enumerate((use,deep,oblique)):
            stats[:,i] += mask.reshape(-1,4).sum(0)
        maximum = np.maximum(maximum,np.where(use,depth,0).reshape(-1,4).max(0))
    return dict(nodes=stats.tolist(),peak=maximum.tolist(),faces=int(good.sum()))


def veto(report):
    return any(not valid or deep for valid,deep,_ in report['nodes'])
