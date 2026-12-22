"""E073. Report tangential warnings separately from normal-aligned depth."""
import numpy as np
from bitedata.refine import apply
from .reverse_depth_t017 import vertices,Surface,StableFace,rigid


def screen(upper,lower,q,guard):
    guard()
    if not rigid(q):
        raise ValueError('invalid transform')
    surf = StableFace(Surface(*upper))
    x,n = vertices(*lower)
    count = deep = oblique = 0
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
        # Keep the original warning count recoverable. Oblique does not mean safe.
        aligned = -s >= np.sqrt(.5)*d
        oblique += int((bad&~aligned).sum())
        bad &= aligned
        count += int(valid.sum())
        deep += int(bad.sum())
        if bad.any():
            depth = max(depth,float(-s[bad].min()))
    return dict(valid=count,deep=deep,depth=depth,oblique=oblique)
