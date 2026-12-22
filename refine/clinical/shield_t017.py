"""E025. Small rigid step constrained by the existing sampled contacts."""
import numpy as np
from .motion_guard import rigid
from .rollback_t017 import eligible


def constraints(q,signed,normals,valid,contact):
    # Positive rows point towards the exterior. Contact rows also cap separation.
    center = q.mean(0)
    j = np.column_stack((np.cross(q-center,normals)/20.,normals))
    return (np.vstack((j[valid],-j[contact],j[contact])),
            np.concatenate((-.49-signed[valid],signed[contact]-.299,-.299-signed[contact])))


def solve(a,b):
    from scipy.optimize import minimize
    result = minimize(lambda x:.5*(x@x),np.zeros(6),jac=lambda x:x,method='SLSQP',
                      constraints=dict(type='ineq',fun=lambda x:a@x-b,jac=lambda x:a),
                      options=dict(maxiter=40,ftol=1e-10))
    if not result.success or not np.all(np.isfinite(result.x)) or np.min(a@result.x-b)<-1e-7:
        return None
    return result.x


def preserves(old,new,stats):
    return (old.sum()>=18 and not (old & ~new).any() and stats['valid']>=100
            and stats['depth_mm']==0 and stats['suspected_mm2']==0)


def propose(mesh,start,end,guard):
    from scipy.spatial.transform import Rotation
    from .support import inspect_pose
    if not rigid(start) or not rigid(end):
        raise ValueError('nonrigid input')
    first = mesh.evaluate(start)[0]
    last,mask,_ = mesh.evaluate(end)
    if not eligible(first,last):
        return end,dict(action='unchanged')
    if mask.sum()<18:
        return end,dict(action='unsupported')
    if last['depth_mm']>.74:
        return end,dict(action='deep')
    guard()
    q,d,s,n,valid,_ = inspect_pose(mesh.up,mesh.un,mesh.mask,mesh.lower,end)
    assert np.array_equal(mask,valid & (d<=.3))
    x = solve(*constraints(q,s,n,valid,mask))
    if x is None:
        return end,dict(action='infeasible')
    step = np.eye(4)
    step[:3,:3] = Rotation.from_rotvec(x[:3]/20.).as_matrix()
    center = q.mean(0)
    step[:3,3] = center+x[3:]-step[:3,:3]@center
    motion = float(np.linalg.norm(q@step[:3,:3].T+step[:3,3]-q,axis=1).max())
    pose = step@end
    if not rigid(pose) or not 0<=motion<=.25:
        return end,dict(action='motion')
    guard()
    stats,contact,_ = mesh.evaluate(pose)
    if not preserves(mask,contact,stats):
        return end,dict(action='contact' if (mask & ~contact).any() else 'surface')
    return pose,dict(action='shield',motion=motion,retained=int(mask.sum()))
