import unittest
import numpy as np
from .tangent_t017 import eligible,offsets,safe


class TangentTest(unittest.TestCase):
    def test_gate(self):
        a = dict(depth_mm=1.5,suspected_mm2=10)
        b = dict(valid=100,contact_mm2=49)
        self.assertTrue(eligible(a,b))
        self.assertFalse(eligible(dict(a,depth_mm=1.49),b))
        self.assertFalse(eligible(a,dict(b,contact_mm2=50)))
        self.assertFalse(eligible(a,dict(b,valid=99)))

    def test_plane(self):
        p = np.random.default_rng(13).normal(size=(100,3))*[15,5,1]
        n = np.tile([0.,0.,1.],(100,1))
        a = np.array(offsets(p,n))
        self.assertEqual(len(a),6)
        np.testing.assert_allclose(a[:,2],0,atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(a,axis=1),3,atol=1e-12)
        r = np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
        moved = np.array(offsets(p@r.T+np.array([30.,-10.,15.]),n@r.T))
        for x in a@r.T:
            self.assertLess(np.linalg.norm(moved-x,axis=1).min(),1e-10)
        self.assertFalse(offsets(p,n*0))
        self.assertFalse(offsets(p*0,n))

    def test_acceptance(self):
        a = dict(valid=100,contact_mm2=40,suspected_mm2=1,depth_mm=.6)
        b = dict(a,contact_mm2=60)
        self.assertTrue(safe(a,b,18))
        self.assertFalse(safe(a,b,17))
        for k,x in [('valid',99),('contact_mm2',59.99),('suspected_mm2',1.01),('depth_mm',.61)]:
            self.assertFalse(safe(a,dict(b,**{k:x}),18))
