"""E088. Search open vertex normal cones for possible forward warnings.

For exact vertex ownership, x-v has nonpositive dot product with every
incident edge from v. Intersect this cone, the signed depth half-space and
the competing vertex bisectors with upper triangles. The resulting outer
bound is not a proof of ownership. Check witnesses against StableFace.
Only the first incident triangle under a fixed face ordering is targeted.
"""
import numpy as np
from scipy.spatial import cKDTree
from bitedata.refine import apply
from .surface import Surface,topology
from .stable_face_t017 import StableFace
from .baseline import rigid


def clip(poly,a,b):
    """Keep a.x <= b, vertices in cyclic order, retaining degenerate contacts."""
    gap = poly@a-b
    keep = gap<=0
    if keep.all() or not keep.any():
        return poly[keep]
    out = []
    for i in range(len(poly)):
        if keep[i]!=keep[i-1]:
            t = gap[i-1]/(gap[i-1]-gap[i])
            out.append(poly[i-1]+t*(poly[i]-poly[i-1]))
        if keep[i]:
            out.append(poly[i])
    return np.asarray(out)


def closest(poly,normal):
    # Project the origin onto the plane, or clamp to the closest edge.
    a = normal*(normal@poly[0])
    e = np.roll(poly,-1,axis=0)-poly
    side = np.cross(e,a-poly)@normal
    if len(poly)>=3 and side.min()>=-1e-12 and side.sum()>1e-12:
        return a
    t = -(poly*e).sum(1)/np.maximum((e*e).sum(1),1e-30)
    p = poly+np.clip(t,0,1)[:,None]*e
    return p[(p*p).sum(1).argmin()]


def boundary(f):
    edges = np.sort(np.stack((f,np.roll(f,1,axis=1)),axis=2).reshape(-1,2),axis=1)
    pairs,count = np.unique(edges,axis=0,return_counts=True)
    rim = np.unique(pairs[count==1])
    adj = {v:set() for v in rim}
    for a,b in pairs:
        if a in adj:
            adj[a].add(b)
        if b in adj:
            adj[b].add(a)
    return adj


def inspect(upper,lower,p,guard):
    guard()
    if not rigid(p):
        raise ValueError('pose')
    tri,n,valid,_ = topology(*upper)
    tri = apply(p,tri[valid].reshape(-1,3)).reshape(-1,3,3)
    n = n[valid]@p[:3,:3].T
    if not len(tri):
        raise ValueError('empty valid region')
    centers = tri.mean(1)
    radius = np.linalg.norm(tri-centers[:,None],axis=2).max(1)
    tree = cKDTree(centers)
    v,f = lower
    target = StableFace(Surface(v,f))
    first = np.full(len(v),len(f),int)
    np.minimum.at(first,f.ravel(),np.repeat(np.arange(len(f)),3))
    vt = cKDTree(v[first<len(f)])
    tested = cells = 0
    probes,owners = [],[]
    for i,adj in boundary(f).items():
        guard()
        face = first[i]
        if not target.good[face]:
            continue
        tested += 1
        z = v[i]
        normal = target.n[face]
        ids = np.asarray(tree.query_ball_point(z,2+radius.max()+1e-8),int)
        ids = ids[(n[ids]@normal<=-.5+1e-10)&
                  (np.linalg.norm(centers[ids]-z,axis=1)<=2+radius[ids]+1e-8)]
        # The v-nearest region lies on the inner side of all these planes.
        a = np.vstack((normal,v[sorted(adj)]-z))
        b = np.zeros(len(a))+1e-9
        b[0] -= .5
        ids = ids[((tri[ids]-z)@a.T<=b).any(1).all(1)]
        if not len(ids):
            continue
        others = vt.data[vt.query_ball_point(z,4.000001)]-z
        bisect = .5*(others*others).sum(1)+1e-9
        for k in ids:
            poly = tri[k]-z
            for h,r in zip(a,b):
                poly = clip(poly,h,r)
                if not len(poly):
                    break
            if not len(poly):
                continue
            for j in np.flatnonzero(((others@poly.T)>bisect[:,None]).any(1)):
                poly = clip(poly,others[j],bisect[j])
                if not len(poly):
                    break
            if not len(poly):
                continue
            foot = closest(poly,n[k])
            if np.linalg.norm(foot)>2+1e-8:
                continue
            cells += 1
            for x in (poly.mean(0),.8*foot+.2*poly.mean(0),foot):
                probes.append(x+z)
                owners.append((face,k))
    hits = 0
    depth = 0.
    if probes:
        guard()
        x = np.asarray(probes)
        d,j = target.closest(x)
        owner,k = np.asarray(owners).T
        s = np.sum((target.tri[j,0]-x)*target.n[j],1)
        ok = (d<=2)&(j==owner)&(s>.5)&((n[k]*target.n[j]).sum(1)<=-.5)
        hits = int(ok.sum())
        if hits:
            depth = float(s[ok].max())
    return dict(tested=tested,cells=cells,hits=hits,depth=depth)
