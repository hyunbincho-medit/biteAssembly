import unittest
import numpy as np
from bitedata.refine import apply
from .baseline import rigid
from .release import release_step, supported


class TestRelease(unittest.TestCase):
    def test_bound(self):
        rng = np.random.default_rng(1704)
        q = rng.normal(size=(100,3))*10
        n = np.tile([0.,0.,1.],(100,1))
        m = np.ones(100,bool)
        s = np.full(100,-.35)
        a = release_step(q,s,n,m)
        self.assertTrue(rigid(a))
        diff = apply(a,q)-q
        self.assertLessEqual(np.linalg.norm(diff,axis=1).max(),.25000001)
        self.assertGreater(diff[:,2].mean(),0)
        np.testing.assert_array_equal(release_step(q,s,n,~m),np.eye(4))
        np.testing.assert_array_equal(release_step(q,-s,n,m),np.eye(4))

    def test_support(self):
        r = dict(valid=100, contact=18, spread1=6., spread2=.8, neg_rms=.006, p05=.1)
        self.assertTrue(supported(r))
        for key,value in [('contact',17),('valid',99),('spread2',.79),('neg_rms',.01),('p05',-.01)]:
            self.assertFalse(supported(dict(r,**{key:value})))
