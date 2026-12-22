"""Screen lower vertices against the upper surface in its own coordinate frame."""
import numpy as np
from bitedata.refine import apply
from .surface import topology,Surface
from .stable_face_t017 import StableFace
from .baseline import rigid


def vertices(v,f):
    tri,_,good,_ = topology(v,f)
    # Drop open seams, isolated vertices, degeneracies and ambiguous normals.
    cross = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    n = np.zeros((len(v),3),dtype=float)
    for col in f.T:
        np.add.at(n,col,cross)
    lengths = np.linalg.norm(n,axis=1)
    valid = lengths>1.e-12
    valid[f[~good]] = False
    return v[valid], n[valid]/lengths[valid,None]


def screen(upper,lower,q,guard):
    guard()
    if not rigid(q):
        raise ValueError('invalid transform')
    surf = StableFace(Surface(*upper))
    x,n = vertices(*lower)
    count = deep = 0
    depth = 0.
    for start in range(0,len(x),4096):
        guard()
        p = apply(np.linalg.inv(q),x[start:start+4096])
        d,j = surf.closest(p)
        normal = surf.n[j]
        opposed = ((n[start:start+4096]@q[:3,:3])*normal).sum(1)<=-.5
        valid = (d<=2)&surf.good[j]&opposed
        s = ((p-surf.tri[j,0])*normal).sum(1)
        bad = valid&(s<-.5)
        count += int(valid.sum())
        deep += int(bad.sum())
        if bad.any():
            depth = max(depth,float(-s[bad].min()))
    return dict(valid=count,deep=deep,depth=depth)
