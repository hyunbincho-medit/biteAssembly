"""Contact diagnostics. Input coordinates are in mm; no prior bite pose is needed."""
import numpy as np
from bitedata.refine import apply
from .baseline import rigid


def inspect_pose(upper, normals, valid_upper, lower, pose):
    if not rigid(pose):
        raise ValueError("invalid rigid pose")
    q = apply(pose, upper)
    d,j = lower.closest(q)
    n = lower.n[j]
    u = normals @ pose[:3,:3].T
    s = ((q - lower.tri[j,0])*n).sum(1)
    opposed = (u*n).sum(1)<=-.5
    near = d<=2
    mask = near & valid_upper & lower.good[j] & opposed
    return q, d, s, n, mask, near


def footprint(q, d, s, n, valid, near):
    # Measure spread intrinsically without a global arch axis or GT landmarks.
    contact = valid & (d<=.3)
    pts = q[contact]
    spread = np.zeros(3)
    if len(pts)>=3:
        spread = np.linalg.svd(pts-pts.mean(0), compute_uv=False)/np.sqrt(len(pts))
    count = int(valid.sum())
    deep = valid & (s<-.2)
    return dict(near=int(near.sum()), valid=count, contact=len(pts),
                fraction=len(pts)/max(count,1), spread1=spread[0], spread2=spread[1],
                neg02=int(deep.sum()), neg05=int((valid & (s<-.5)).sum()),
                neg_fraction=deep.sum()/max(1,count),
                p05=np.percentile(s[valid],5) if count else None,
                neg_rms=np.sqrt((np.minimum(s[valid],0)**2).mean()) if count else None,
                ambiguous=int((valid & (d>.1) & (np.abs(s)<.5*d)).sum()))
