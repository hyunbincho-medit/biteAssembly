"""E103. Mesh-supported release, without reference transformations or labels."""
import numpy as np
from scipy.spatial import cKDTree
from bitedata.refine import apply


def inspect(mesh,pose):
    x=apply(pose,mesh.up)
    d,j=mesh.lower.closest(x)
    n=mesh.lower.n[j]
    valid=(d<=2)&mesh.mask&mesh.lower.good[j]&(((mesh.un@pose[:3,:3].T)*n).sum(1)<=-.5)
    depth=((mesh.lower.tri[j,0]-x)*n).sum(1)
    contact=valid&(d<=.3)
    deep=valid&(depth>.20)
    return dict(x=x,n=n,depth=depth,valid=valid,contact=contact,deep=deep,
                peak=float(max(0.,depth[valid].max(initial=0.))),aligned=depth>=.8*d)


def step(state):
    ids=np.flatnonzero(state['deep']&state['aligned'])
    if len(ids)<2:
        return None
    depth=state['depth'][ids]
    centers=state['x'][ids]
    normals=state['n'][ids]
    neighborhood=cKDTree(centers)
    for a in np.argsort(-depth,kind='stable'):
        ns=neighborhood.query_ball_point(centers[a],2.)
        near=[k for k in ns if normals[k]@normals[a]>=.8]
        if len(near)<2:
            continue
        direction=normals[near].mean(axis=0)
        direction/=np.linalg.norm(direction)
        return min(.10,depth[a]-.16)*direction
    return None


def safe(old,new):
    c,v=old['contact'],old['valid']
    if (new['contact']&c).sum()<.90*c.sum() or new['contact'].sum()<18:
        return False
    if (new['valid']&v).sum()<.95*v.sum():
        return False
    return bool(new['peak']<=old['peak']-.01 and new['deep'].sum()<=old['deep'].sum()
                and ((new['depth']>.5)&new['valid']).sum()<=((old['depth']>.5)&v).sum())


def propose(mesh,initial,pose,fraction,guard):
    guard()
    old=inspect(mesh,pose)
    def stay(reason):
        return pose,old,old,reason
    if np.allclose(initial,pose,rtol=0,atol=1e-10):
        return stay('preserved')
    if old['contact'].sum()<18:
        return stay('sparse')
    move=step(old)
    if move is None:
        return stay('unsupported')
    candidate=pose.copy()
    candidate[:3,3]+=move
    guard()
    after=inspect(mesh,candidate)
    if not safe(old,after):
        return stay('geometry')
    if fraction(after['x'])>fraction(old['x']):
        return stay('fraction')
    return candidate,old,after,'released'
