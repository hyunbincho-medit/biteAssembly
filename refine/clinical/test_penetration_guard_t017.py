"""Analytic triangles represented by a plane. No source data and no GT input."""
import unittest
from types import SimpleNamespace
import numpy as np
from .penetration_guard_t017 import propose,step,safe


class ReliefTest(unittest.TestCase):
    def plane(self,n=2,shallow=.12):
        up=np.c_[np.arange(26)*.25,np.zeros(26),np.r_[np.full(n,-.25),np.full(26-n,shallow)]]
        normal=np.array([[0.,0.,1.]])
        lower=SimpleNamespace(n=normal,good=np.array([True]),tri=np.zeros((1,3,3)),
                closest=lambda x:(abs(x[:,2]),np.zeros(len(x),int)))
        return SimpleNamespace(lower=lower,up=up,mask=np.ones(26,bool),un=np.tile(-normal,(26,1)))

    def call(self,m,frac=lambda x:0.,same=False):
        initial=np.eye(4)
        if not same:initial[0,3]=1.
        return propose(m,initial,np.eye(4),frac,lambda:None)

    def test_relief(self):
        p,a,b,reason=self.call(self.plane())
        self.assertEqual(reason,'released')
        self.assertAlmostEqual(p[2,3],.09)
        self.assertAlmostEqual(b['peak'],.16)
        self.assertTrue(safe(a,b))
        self.assertLessEqual(np.linalg.norm(p[:3,3]),.10)

    def test_guards(self):
        self.assertEqual(self.call(self.plane(1))[-1],'unsupported')
        self.assertEqual(self.call(self.plane(),same=True)[-1],'preserved')
        self.assertEqual(self.call(self.plane(shallow=.27))[-1],'geometry')
        self.assertEqual(self.call(self.plane(),lambda x:x[0,2])[-1],'fraction')
        m=self.plane()
        m.mask[0]=False
        self.assertEqual(self.call(m)[-1],'unsupported')
        m.mask[:]=False
        self.assertEqual(self.call(m)[-1],'sparse')

    def test_no_closing_gap(self):
        p,*_,reason=self.call(self.plane(0))
        np.testing.assert_array_equal(p,np.eye(4))
        self.assertEqual(reason,'unsupported')
