"""E053. Explain lost correspondences using only the observed oriented mesh."""
import numpy as np
from bitedata.refine import apply


def perimeter(v, f):
    """One simple directed rim. Reject seams, holes and ambiguous boundaries."""
    a = f.ravel()
    b = np.roll(f, -1, axis=1).ravel()
    code = np.minimum(a,b).astype(np.int64)*len(v) + np.maximum(a,b)
    _, inv, counts = np.unique(code,return_inverse=True,return_counts=True)
    if np.any(a==b) or np.any(counts>2) or np.any(
            np.bincount(inv,weights=np.sign(a-b))[counts==2]):
        return None
    ids = np.flatnonzero(counts[inv]==1)
    if len(ids)<3:
        return None
    links = dict(zip(a[ids],b[ids]))
    if len(links)!=len(ids):
        return None
    start = cur = a[ids[0]]
    for _ in ids:
        if cur not in links:
            return None
        cur = links.pop(cur)
    if cur!=start:
        return None
    return a[ids],b[ids],ids//3


def explain(mesh, lower, pose, lost, guard):
    """A loss may be outside the rim or on an excluded incident triangle.
    No credit is added to valid area, contact or penetration estimates.
    """
    guard()
    v,f = lower
    out = np.zeros(len(lost),bool)
    rim = perimeter(v,f)
    if rim is None:
        return out, 'topology'
    i,j,face = rim
    a = v[i]
    e = v[j]-a
    length = np.linalg.norm(e,axis=1)
    n = mesh.lower.n[face]
    if np.any(length<1e-9) or np.any(np.linalg.norm(n,axis=1)<.99):
        return out, 'degenerate'
    t = e/length[:,None]
    outward = np.cross(t,n)
    q = apply(pose,mesh.up)
    u = mesh.un@pose[:3,:3].T
    idx = np.flatnonzero(lost)
    # Bound peak allocation even for fine meshes with long perimeters.
    for rows in np.array_split(idx,1+len(idx)//32):
        if not len(rows):
            continue
        dist = np.full(len(rows),np.inf)
        edge = np.zeros(len(rows),int)
        for first in range(0,len(i),2048):
            guard()
            sl = slice(first,first+2048)
            diff = q[rows,None]-a[sl]
            s = np.clip(np.einsum('ijk,jk->ij',diff,t[sl]),0,length[sl])
            diff -= s[:,:,None]*t[sl]
            d2 = np.einsum('ijk,ijk->ij',diff,diff)
            k = d2.argmin(1)
            d = d2[np.arange(len(rows)),k]
            hit = d<dist
            dist[hit],edge[hit] = d[hit],first+k[hit]
        near, fid = mesh.lower.closest(q[rows])
        aligned = (u[rows]*n[edge]).sum(1)<=-.5
        outside = ((q[rows]-a[edge])*outward[edge]).sum(1)>=0
        incident = (near<=2)&np.isin(fid,face)&((mesh.lower.n[fid]*u[rows]).sum(1)<=-.5)
        # A flipped or otherwise invalid interior match cannot be excused.
        out[rows] = (dist<=36)&aligned&(incident | (outside&(near>2)))
    return out, 'simple'
