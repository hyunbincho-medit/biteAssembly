"""E056. Estimate inward direction from the visible surface, not the edge tangent."""
import numpy as np
from scipy.spatial import cKDTree
from bitedata.refine import apply
from .open_edge_t017 import perimeter


def classify(mesh,lower,pose,lost,guard):
    guard()
    v,f = lower
    result = np.zeros(len(lost),bool)
    rim = perimeter(v,f)
    if rim is None or not lost.any():
        return result
    i,j,face = rim
    a,b = v[i],v[j]
    e = b-a
    den = (e*e).sum(1)
    if np.any(den<1.e-18):
        return result
    tri = mesh.lower.tri
    n = mesh.lower.n
    centers = tri.mean(1)
    area = np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    tree = cKDTree(centers)
    ids = np.flatnonzero(lost)
    points = apply(pose,mesh.up)
    u = mesh.un@pose[:3,:3].T
    d,idx = mesh.lower.closest(points[ids])
    valid = (d<=2)&np.isin(idx,face)&((n[idx]*u[ids]).sum(1)<=-.5)
    result[ids[valid]] = True
    for k in ids[d>2]:
        guard()
        q = points[k]
        t = np.clip(((q-a)*e).sum(1)/den,0,1)
        foot = a+t[:,None]*e
        dist = np.linalg.norm(q-foot,axis=1)
        w = dist.argmin()
        if not 2<dist[w]<=6 or n[face[w]]@u[k]>-.5:
            continue
        rows = tree.query_ball_point(foot[w],2.)
        if len(rows)<6 or area[rows].sum()<=1.e-9:
            continue
        normal = np.average(n[rows],weights=area[rows],axis=0)
        if np.linalg.norm(normal)<.9:
            continue
        normal /= np.linalg.norm(normal)
        inward = np.average(centers[rows],weights=area[rows],axis=0)-foot[w]
        inward -= (inward@normal)*normal
        length = np.linalg.norm(inward)
        direction = (q-foot[w])/dist[w]
        result[k] = (length>=.4 and abs(direction@normal)<=.5 and
                     direction@inward<=-length*np.sqrt(.5))
    return result
