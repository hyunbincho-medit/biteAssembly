"""E091. Veto if any incident valid face could give an open-vertex alarm.

This is a necessary-region test. Nonincident competitors are omitted,
so the region may be larger than the actual Voronoi cell. The guarantee
is restricted to exact vertex projections, not edges or arbitrary defects.
"""
import numpy as np
from scipy.spatial import cKDTree
from bitedata.refine import apply
from .rim_cone_t017 import boundary,clip,closest,topology,rigid
from . import interior_fit_t017 as fit


def possible(upper,lower,p,guard):
    guard()
    if not rigid(p):
        raise ValueError('pose')
    tri,n,mask,_ = topology(*upper)
    if not mask.any():
        return True
    tri = apply(p,tri[mask].reshape(-1,3)).reshape(-1,3,3)
    n = n[mask]@p[:3,:3].T
    centers = tri.mean(1)
    radius = np.linalg.norm(tri-centers[:,None],axis=2).max(1)
    bound = 2+radius.max()+1e-8
    tree = cKDTree(centers)
    v,f = lower
    _,norm,valid,_ = topology(v,f)
    adj = boundary(f)
    incident = {i:[] for i in adj}
    for face in np.flatnonzero(valid & np.isin(f,list(adj)).any(1)):
        for i in f[face]:
            if i in incident:
                incident[i].append(face)
    for i,faces in incident.items():
        guard()
        if not faces:
            continue
        z = v[i]
        ids = np.asarray(tree.query_ball_point(z,bound),int)
        if not len(ids):
            continue
        ids = ids[np.linalg.norm(centers[ids]-z,axis=1)<=2+radius[ids]+1e-8]
        edges = v[sorted(adj[i])]-z
        ids = ids[((tri[ids]-z)@edges.T<=1e-9).any(1).all(1)]
        if not len(ids):
            continue
        normals = norm[faces]
        near = (n[ids]@normals.T<=-.5+1e-10)&(((tri[ids]-z)@normals.T<=-.5+1e-9).any(1))
        for r,s in zip(*np.where(near)):
            k = ids[r]
            poly = clip(tri[k]-z,normals[s],-.5+1e-9)
            for edge in edges:
                if not len(poly):
                    break
                poly = clip(poly,edge,1e-9)
            if len(poly) and np.linalg.norm(closest(poly,n[k]))<=2+1e-8:
                return True
    return False


def propose(m,upper,lower,q,guard):
    result,action = fit.propose(m,upper,lower,q,guard)
    if result and possible(upper,lower,result['selected'],guard):
        return {},'rim'
    return result,action
