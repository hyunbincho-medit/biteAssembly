import numpy as np
from .band_tree_t017 import BandTree,predict


def test_tree():
    rng = np.random.default_rng(42)
    low = np.array([[0.,0,0],[0.,2,0],[0.,-2,0]])
    q = np.array([[x,0,0] for x in (0,np.nextafter(3.,0),3.,np.nextafter(3.,4.),99)])
    d,j = BandTree(low,3.).query(q)
    assert (d<3).tolist()==[True,True,False,False,False] and np.all(j<len(low))
    for band in (3.,7.):
        for cloud in (low,rng.normal(size=(100,3)),np.zeros((2,3))):
            pts = rng.normal(size=(500,3))*5
            dist = np.linalg.norm(pts[:,None,:]-cloud[None,:,:],axis=2)
            v,idx = BandTree(cloud,band).query(pts)
            ok = dist.min(1)<band
            assert np.array_equal(v<band,ok)
            np.testing.assert_allclose(v[ok],dist.min(1)[ok],atol=1e-12)
            np.testing.assert_allclose(v[ok],dist[np.arange(len(v)),idx][ok],atol=1e-12)


def test_solver():
    from .baseline import predict as baseline
    rng = np.random.default_rng(101)
    for x in (0,2,20):
        up = rng.normal(size=(550,3))*3
        low = rng.normal(size=(610,3))*3+x
        normal = rng.normal(size=low.shape)
        a,b = baseline(up,low,normal,np.eye(4))
        c,d = predict(up,low,normal,np.eye(4))
        assert np.array_equal(a,c) and b==d


if __name__=='__main__':
    test_tree()
    test_solver()
