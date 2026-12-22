"""Synthetic plane with independent jaw frames. No scan, split or GT inputs."""
import numpy as np
from .live_route_t017 import refine_pose as original
from .fast_live_t017 import refine_pose as fast
from .support import inspect_pose


def transform(a,x):
    return x@a[:3,:3].T+a[:3,3]


class Plane:
    def __init__(self,t):
        self.n = t[None,:3,2]
        self.tri = t[None,None,:3,3]
        self.good = np.ones(1,dtype=bool)

    def closest(self,points):
        d = abs((points-self.tri[0,0])@self.n[0])
        return d,np.zeros(len(d),dtype=int)


class Geometry:
    def __init__(self,points,u,v):
        self.up = transform(u,points)
        self.un = np.tile(-u[:3,2],(len(points),1))
        self.mask = np.ones(len(points),dtype=bool)
        self.lower = Plane(v)

    def evaluate(self,p):
        _,d,s,_,valid,_ = inspect_pose(self.up,self.un,self.mask,self.lower,p)
        contact = valid & (d<=.3)
        pen = valid & (s<-.5)
        return dict(valid=int(valid.sum()),contact_mm2=float(contact.sum()),
                    suspected_mm2=float(pen.sum()),depth_mm=-s[pen].min() if pen.any() else 0.),contact,valid


def test_frames():
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(27)
    up = rng.normal(size=(256,3))*[11,4,.012]
    low = rng.normal(size=(400,3))*[14,6,0]
    u,v = np.eye(4),np.eye(4)
    u[:3,:3],v[:3,:3] = Rotation.from_rotvec([[.18,-.32,.5],[-.45,.26,.36]]).as_matrix()
    u[:3,3],v[:3,3] = [5,9,-13],[-8,6,7]
    unit = np.eye(4)
    for z in (.13,1.1,-.75,3.4):
        start = np.eye(4)
        start[:3,3] = [1.35,-.15,z]
        expected = None
        for a,b in ((unit,unit),(u,v)):
            mesh = Geometry(up,a,b)
            args = (mesh,transform(b,low),np.tile(b[:3,2],(len(low),1)),
                    b@start@np.linalg.inv(a),lambda:None)
            x,y,log = original(*args)
            p,q,test = fast(*args)
            assert np.array_equal(x,p) and np.array_equal(y,q)
            assert all(log[k]==test[k] for k in ('action','route'))
            if expected is None:
                expected = x,y,test
            else:
                assert test==expected[2]
                for pose,ref in zip((x,y),expected[:2]):
                    np.testing.assert_allclose(np.linalg.inv(b)@pose@a,ref,atol=1e-8,rtol=0)


if __name__=='__main__':
    test_frames()
