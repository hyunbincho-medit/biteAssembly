import numpy as np
from .rollback_t017 import interpolate,propose,eligible,STEPS


def pose(theta,v):
    a = np.eye(4)
    c,s = np.cos(theta),np.sin(theta)
    a[:2,:2] = [[c,-s],[s,c]]
    a[:3,3] = v
    return a


def test_blend():
    a,b = pose(.1,[1,2,3]),pose(-.5,[4,3,2])
    u,v = pose(.8,[4,5,-8]),pose(-.2,[10,4,3])
    center = np.array([6.,3.,-1.,1.])
    for f in STEPS:
        p = interpolate(a,b,center[:3],f)
        np.testing.assert_allclose(p@center,((1-f)*a+f*b)@center,atol=1e-11)
        q = interpolate(u@a@np.linalg.inv(v),u@b@np.linalg.inv(v),(v@center)[:3],f)
        np.testing.assert_allclose(q,u@p@np.linalg.inv(v),atol=1e-11)


class Mock:
    up = np.zeros((120,3))
    retained = 21
    def evaluate(self,p):
        x = p[0,3]
        pen = float(x>.76)
        n = 30 if pen else self.retained
        return dict(valid=100,contact_mm2=n,suspected_mm2=pen,depth_mm=pen),np.arange(120)<n,None


def test_gate():
    a,b = np.eye(4),pose(0,[1,0,0])
    m = Mock()
    p,t = propose(m,a,b,lambda:None)
    assert t==dict(action='partial',fraction=.75,overlap=.7)
    assert p[0,3]==.75
    m.retained = 20
    p,t = propose(m,a,b,lambda:None)
    assert t['action']=='contact' and np.array_equal(p,b)
    assert not eligible(m.evaluate(b)[0],m.evaluate(b)[0])
    assert not eligible(m.evaluate(a)[0],m.evaluate(a)[0])


if __name__=='__main__':
    test_blend()
    test_gate()
