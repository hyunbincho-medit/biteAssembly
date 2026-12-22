"""D-034 reference parity in mm, boundary counts and guard behavior."""
import unittest
import numpy as np
from bitedata import metrics as common
from . import d034_reference_t017 as frozen
from .penetration_preserve_t017 import propose
from .test_penetration_guard_t017 import ReliefTest as Plane
from .test_penetration_preserve_t017 import run


class PenetrationTest(unittest.TestCase):
    def test_parity(self):
        rng=np.random.default_rng(104)
        x,y,n=rng.normal(size=(3,128,3))
        n/=np.linalg.norm(n,axis=1,keepdims=True)
        for scale in (1.,50.):
            args=(x/scale,n,y/scale)
            for name in ('contact_metrics','max_penetration_mm'):
                self.assertEqual(getattr(common,name)(*args,scale=scale),getattr(frozen,name)(*args,scale=scale))

    def test_point_definition(self):
        x=np.zeros((1,3))
        n=np.array([[0.,0.,1.]])
        y=np.array([[0.,0.,v] for v in (-.5,-.6,-2.,-5.,.1)])
        self.assertEqual(common.contact_metrics(x,n,y,scale=1.)['pen_frac'],.2)
        self.assertEqual(common.max_penetration_mm(x,n,y,scale=1.),2.)
        self.assertEqual(common.max_penetration_mm(x,n,y[-1:],scale=1.),-.1)
        self.assertEqual(common.max_penetration_mm(x,n,y[3:4],scale=1.),-5.)

    def test_gt_not_requested_and_stop(self):
        run()
        sample=Plane().plane(shallow=.24)
        start=np.eye(4)
        start[0,3]=1.
        out=propose(sample,start,np.eye(4),lambda x:0.,lambda:None)
        sample.gt=np.full((4,4),np.nan)
        other=propose(sample,start,np.eye(4),lambda x:0.,lambda:None)
        np.testing.assert_array_equal(out[0],other[0])
        def stop():
            raise SystemExit(75)
        with self.assertRaises(SystemExit):
            propose(sample,start,np.eye(4),lambda x:0.,stop)
