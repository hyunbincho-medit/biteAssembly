import unittest
import numpy as np
from .anchor_t017 import eligible, rotation_angle, damp, propose


def rotation(a):
    a = np.radians(a)
    c,s = np.cos(a),np.sin(a)
    return np.array([[c,-s,0.,1.],[s,c,0.,-1.],[0.,0.,1.,2.],[0.,0.,0.,1.]])


class AnchorTest(unittest.TestCase):
    def test_midpoint(self):
        start,end = rotation(-13),rotation(5)
        q = np.array([2.,3.,4.])
        m = damp(start,end,q)
        self.assertAlmostEqual(rotation_angle(start,m),9)
        np.testing.assert_allclose(m@np.r_[q,1],end@np.r_[q,1],atol=1e-10)
        a,b = rotation(50),rotation(-30)
        moved = damp(a@start@np.linalg.inv(b),a@end@np.linalg.inv(b),(b@np.r_[q,1])[:3])
        np.testing.assert_allclose(moved,a@m@np.linalg.inv(b),atol=1e-10)
        for bad in (np.zeros((4,4)),rotation(130)):
            with self.assertRaises(ValueError):
                damp(start,bad,q)

    def test_boundary(self):
        self.assertTrue(eligible(dict(valid=100,neg_rms=.05),1,2))
        self.assertFalse(eligible(dict(valid=99),1,2))
        self.assertFalse(eligible(dict(valid=100,neg_rms=.051),1,2))
        self.assertFalse(eligible(dict(valid=100,neg_rms=.05),1,1.99))

    def test_safety(self):
        class Mesh:
            up = np.random.default_rng(80).normal(size=(40,3))*10
            def evaluate(self, pose):
                ok = np.allclose(pose,rotation(5))
                return dict(suspected_mm2=0,depth_mm=0 if ok else depth),np.arange(40)<(40 if ok else n),None
        for n,depth,key in [(28,0,'damp'),(27,0,'contact'),(40,.1,'penetration')]:
            pose,info = propose(Mesh(),rotation(0),rotation(5),dict(valid=100,neg_rms=0),2)
            self.assertEqual(info['action'],key)
            if key!='damp':
                np.testing.assert_array_equal(pose,rotation(5))
