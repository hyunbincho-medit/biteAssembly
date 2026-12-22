import numpy as np
from .shield_t017 import constraints,preserves,solve


def test_constraints():
    q = np.zeros((21,3))
    q[:,2] = np.linspace(-1,1,len(q))
    s = np.zeros(21)
    s[0] = -.55
    n = np.tile([0.,0.,1.],(len(q),1))
    valid = np.ones(len(q),bool)
    contact = abs(s)<=.3
    a,b = constraints(q,s,n,valid,contact)
    x = np.array([0.,0.,0.,0.,0.,.06])
    assert np.min(a@x-b)>-1e-10 and np.min(a@(x*.99)-b)<0
    assert np.min(a@(x*5)-b)<0
    stats = dict(valid=100,depth_mm=0,suspected_mm2=0)
    assert preserves(contact,valid,stats)
    assert not preserves(contact,contact & (q[:,2]<1),stats)
    assert not preserves(contact,valid,dict(stats,depth_mm=.55))
    return a,b,x


def test_solver():
    a,b,x = test_constraints()
    np.testing.assert_allclose(solve(a,b),x,atol=1e-8)
    assert solve(np.vstack((a,-a[0])),np.r_[b,.01]) is None


if __name__=='__main__':
    test_solver()
