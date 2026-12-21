"""Synthetic invariance, boundary and scoring checks. No patient files."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from .baseline import predict
from .guard import decide
from .pilot import LEVELS, perturb
from .relations import frame
from .replay import paired
from .verify import test_surface as distance_check


class ClinicalChecks(unittest.TestCase):
    def test_contact_guard(self):
        for count, deep, expected in [(24, 4, True), (23, 4, False), (24, 5, False)]:
            x = np.arange(count+deep, dtype=float)*3
            low = np.column_stack([x,x*0,x*0])
            up = low.copy()
            up[:,2] = .3
            up[count:,2] = -.6
            n = np.tile([0.,0.,1.],(len(x),1))
            verdict = decide(up,low,-n,n,np.eye(4))
            self.assertEqual((verdict['support'], verdict['penetration'], verdict['keep']),
                             (count,deep,expected))
            self.assertFalse(decide(up,low,n,n,np.eye(4))['keep'])

    def test_invalid_pose(self):
        t = np.diag([-1.,1.,1.,1.])
        x = np.eye(3)
        result,info = predict(x,x,x,t)
        np.testing.assert_array_equal(result,t)
        self.assertEqual(info['reason'],'invalid_input')

    def test_pose_magnitudes(self):
        c = np.array([5.,12.,-8.])
        for i,(mm,deg) in enumerate(LEVELS):
            t = perturb(c,i,'both',np.eye(3)[0],np.eye(3)[2])
            self.assertAlmostEqual(np.linalg.norm(t[:3,:3]@c+t[:3,3]-c),mm)
            self.assertAlmostEqual(np.rad2deg(Rotation.from_matrix(t[:3,:3]).magnitude()),deg)

    def test_thresholds(self):
        a = np.array([[5.+1e-13, 5.-1e-13, 5.2, 1., 2.]])
        b = np.array([[5.,5.3,5.,1.5,3.]])
        stats = paired(a,b)
        self.assertEqual([stats[k] for k in ['new5','rescued5','ge05','ge1']],[1,1,2,1])
        self.assertEqual(stats['before']['over5'],1)
        self.assertEqual(stats['before']['under1'],0)

    def test_plane(self):
        row = dict(lower_method='B1',upper_method='A13',n_x=0,n_y=0,n_z=1,
                   e1_x=1,e1_y=0,e1_z=0)
        np.testing.assert_allclose(frame(row),np.eye(3))
        self.assertIsNone(frame(dict(row,lower_method='NONE')))
        self.assertIsNone(frame(dict(row,n_z=2)))

    def test_triangles(self):
        distance_check()


if __name__ == '__main__':
    unittest.main()
