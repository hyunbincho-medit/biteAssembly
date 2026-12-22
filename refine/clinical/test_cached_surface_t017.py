import numpy as np
from .cached_surface_t017 import CachedSurface,refine_pose


class SimplePlane:
    tri = n = good = None
    def closest(self,p):
        return abs(p[:,2]),np.zeros(len(p),dtype=int)


def test_exact():
    surface = CachedSurface(SimplePlane())
    x = np.zeros((10,3))
    d,j = surface.closest(x)
    d[:] = j[:] = 5
    d,j = surface.closest(x.copy())
    assert surface.hits==1 and not d.any() and not j.any()
    x[0,2] = np.nextafter(0.,1.)
    assert surface.closest(x)[0][0]>0
    assert surface.misses==2
    for i in range(1,6):
        surface.closest(x+i)
    assert len(surface._entries)==4 and surface.misses==7
    surface.closest(x)
    assert surface.misses==8


def test_live():
    from .test_live_equivalence_t017 import Geometry
    from .fast_live_t017 import refine_pose as fast
    rng = np.random.default_rng(28)
    up = rng.normal(size=(512,3))*[8,4,.012]
    low = rng.normal(size=(450,3))*[9,6,0]
    mesh = Geometry(up,np.eye(4),np.eye(4))
    original = mesh.lower
    for z in (.13,1.1,-.75,3.4):
        start = np.eye(4)
        start[:3,3] = [1.35,-.15,z]
        args = (mesh,low,np.tile([0.,0.,1.],(len(low),1)),start,lambda:None)
        a,b,info = fast(*args)
        for _ in range(2):
            c,d,log = refine_pose(*args)
            assert np.array_equal(a,c) and np.array_equal(b,d)
            assert all(log[k]==v for k,v in info.items())
            assert log['hits']>0 and log['misses']>0 and mesh.lower is original


if __name__=='__main__':
    test_exact()
    test_live()
