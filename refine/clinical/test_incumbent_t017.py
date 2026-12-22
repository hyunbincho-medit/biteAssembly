"""No scan inputs. Test ties, out-of-band results, empty blocks and batch limits."""
import numpy as np
from .surface import Surface
from .center_surface_t017 import CenterSurface
from .incumbent_t017 import IncumbentSurface


def compare(tri, q):
    v = tri.reshape(-1, 3)
    source = Surface(v, np.arange(len(v)).reshape(-1,3))
    ref, test = CenterSurface(source), IncumbentSurface(source)
    d, j = source.closest(q)
    for surface in (ref, test):
        dist, faces = surface.closest(q)
        assert np.array_equal(d, dist) and np.array_equal(j, faces)
    assert test.pairs <= ref.pairs
    return np.array([len(q), ref.pairs, test.pairs])


def test_synthetic():
    rng = np.random.default_rng(34)
    base = np.array([[-1.,-1.,0.],[1.,-1.,0.],[0.,2.,0.]])
    tri = np.stack([base*x for x in (1., .05, .05, .25, 4.)])
    z = np.array([0., .3, .5, 2., np.nextafter(2.,3.), 2.08, 7., 12.])
    points = z[:,None]*[0,0,1.]
    total = compare(tri, points) + compare(tri, points[:0])
    for n in (1, 50, 600):
        t = rng.normal(size=(n, 3, 3))*rng.choice([.05,.15,.6,2.5],size=(n,1,1))
        t += rng.normal(size=(n, 1, 3))*2
        q = np.vstack([t[:,0], t.mean(1), rng.normal(size=(513,3))*[3,3,6],
                       [[1e4,0,0]]])
        total += compare(np.concatenate([t,t[:1]]),q)
    # More than 16384 hits in one block, multiple groups and exact duplicates.
    total += compare(np.repeat(tri, 40, axis=0), rng.normal(size=(517,3))*.1)
    assert total[2] < total[1]
    print('queries, E029 pairs, E034 pairs', *total)


def test_live():
    from .surface import Measure
    from .center_surface_t017 import refine_pose as old
    from .incumbent_t017 import refine_pose as new
    rng = np.random.default_rng(3401)
    x,y = np.meshgrid(np.linspace(-30,30,61),np.linspace(-12,12,25))
    v = np.column_stack([x.ravel(), y.ravel(), 0.03*np.sin(x.ravel())])
    i = np.arange(len(v)).reshape(x.shape)[:-1,:-1].ravel()
    f = np.vstack([np.column_stack([i,i+1,i+62]),np.column_stack([i,i+62,i+61])])
    mesh = Measure.__new__(Measure)
    mesh.lower = Surface(v,f)
    mesh.up = rng.uniform([-21,-8,-.03],[21,8,.03],(256,3))
    mesh.un = np.tile([0.,0.,-1.],(256,1))
    mesh.mask,mesh.area = np.ones(256,bool), 256.
    ln = np.tile([0.,0.,1.],(len(v),1))
    for z in (.12,1.3,-1.6,3.2):
        start = np.eye(4)
        start[:3,3] = [1.,-.5,z]
        a,b,p = old(mesh,v,ln,start.copy(),lambda:None)
        c,d,q = new(mesh,v,ln,start.copy(),lambda:None)
        assert np.array_equal(a,c) and np.array_equal(b,d)
        assert q.pop('pairs')<=p.pop('pairs') and p==q
    print('live matches',4)


if __name__ == '__main__':
    test_synthetic()
    test_live()
