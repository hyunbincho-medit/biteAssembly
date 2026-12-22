"""E055. Smooth boundary co-normals over adjacent edges, in millimetres."""
import numpy as np
from bitedata.refine import apply
from .open_edge_t017 import perimeter


def direction(i,j,a,b,n):
    # Walk along the loop rather than crossing narrow gaps in 3D.
    order = dict(zip(i,range(len(i))))
    ids = [0]
    for _ in range(1,len(i)):
        ids.append(order[j[ids[-1]]])
    edge = b-a
    length = np.linalg.norm(edge,axis=1)
    if length.min()<1.e-9 or np.linalg.norm(n,axis=1).min()<.99:
        return None
    if length.sum()<=3:
        return None
    s = np.r_[0.,np.cumsum(length[ids])]
    mid = s[:-1]+length[ids]*.5
    normals = np.cross(edge,n)[ids]
    integral = np.vstack([np.zeros(3),np.cumsum(normals,axis=0)])

    def at(x):
        turns,rem = np.divmod(x,s[-1])
        return turns[:,None]*integral[-1]+np.column_stack(
            [np.interp(rem,s,y) for y in integral.T])

    out = np.zeros_like(normals)
    # The norm also measures agreement. No renormalization across a corner.
    out[ids] = (at(mid+1.5)-at(mid-1.5))/3
    return out


def classify(mesh,lower,pose,lost,guard):
    guard()
    v,f = lower
    result = np.zeros(len(lost),bool)
    rim = perimeter(v,f)
    if rim is None or not lost.any():
        return result
    i,j,face = rim
    a,b = v[i],v[j]
    n = mesh.lower.n[face]
    normal = direction(i,j,a,b,n)
    if normal is None:
        return result
    edge = b-a
    den = np.sum(edge*edge,axis=1)
    ids = np.flatnonzero(lost)
    points = apply(pose,mesh.up)
    u = mesh.un@pose[:3,:3].T
    for start in range(0,len(ids),32):
        rows = ids[start:start+32]
        p = points[rows]
        distance = np.full(len(rows),np.inf)
        winner = np.zeros(len(rows),int)
        for first in range(0,len(i),2048):
            guard()
            sl = slice(first,first+2048)
            diff = p[:,None]-a[sl]
            frac = np.clip(np.einsum('ijk,jk->ij',diff,edge[sl])/den[sl],0,1)
            diff -= frac[:,:,None]*edge[sl]
            d2 = np.einsum('ijk,ijk->ij',diff,diff)
            k = d2.argmin(1)
            d = d2[np.arange(len(rows)),k]
            hit = d<distance
            distance[hit],winner[hit] = d[hit],first+k[hit]
        w = winner
        diff = p-a[w]
        frac = np.clip((diff*edge[w]).sum(1)/den[w],0,1)
        diff -= frac[:,None]*edge[w]
        projected = (diff*normal[w]).sum(1)
        aligned = (u[rows]*n[w]).sum(1)<=-.5
        d,fid = mesh.lower.closest(p)
        inside = (d<=2)&np.isin(fid,face)&((mesh.lower.n[fid]*u[rows]).sum(1)<=-.5)
        outside = (d>2)&(projected>=.5*np.sqrt(distance))
        result[rows] = aligned&(distance<=36)&(inside|outside)
    return result
