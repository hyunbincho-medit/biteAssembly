import unittest
import numpy as np
from .relax_t017 import eligible, propose


class RelaxTest(unittest.TestCase):
    def test_edges(self):
        for n,a,b,expected in [(99,0,100,True),(100,0,100,False),(5,.1,100,False),
                               (10,0,99,False),(10,0,np.nan,False)]:
            self.assertEqual(eligible(dict(valid=n,contact_mm2=a,suspected_mm2=0),
                                      dict(contact_mm2=b)), expected)

    def test_path(self):
        class Mock:
            up = np.random.default_rng(86).normal(size=(60,3))
            def evaluate(self, pose):
                z = pose[2,3]
                start = z == 0
                full = z == distance
                count = 0 if start else 40 if full else n
                depth = 0 if start or full else blocked
                stats = dict(valid=count, contact_mm2=count*2.5,
                             suspected_mm2=0, depth_mm=depth)
                return stats, np.arange(60)<count, None
        for distance,n,blocked,key in [(4.,20,0,'relax'),(4.,19,0,'rejected'),
                                      (4.,20,.01,'rejected'),(4.001,25,0,'motion')]:
            end = np.eye(4)
            end[2,3] = distance
            result,info = propose(Mock(),np.eye(4),end)
            self.assertEqual(info['action'],key)
            self.assertEqual(result[2,3],distance-(.3 if key=='relax' else 0))
        with self.assertRaises(ValueError):
            propose(Mock(),np.eye(4),np.zeros((4,4)))

    def test_covariant_backtrack(self):
        up = np.random.default_rng(49).normal(size=(60,3))
        class Mesh:
            def __init__(self, world, local):
                self.world = world
                self.up = up @ local[:3,:3].T + local[:3,3]
            def evaluate(self,pose):
                z = (np.linalg.inv(self.world) @ pose @ local)[2,3]
                n = 40 if z>2.8 else 0
                return dict(valid=n,contact_mm2=3*n,suspected_mm2=0,depth_mm=0), np.arange(60)<n,None
        end = np.eye(4)
        end[2,3] = 3
        rot = np.array([[0.,0.,1.,2.],[0.,1.,0.,1.],[-1.,0.,0.,3.],[0.,0.,0.,1.]])
        for world,local in [(np.eye(4),np.eye(4)),(rot,rot@rot)]:
            inv = np.linalg.inv(local)
            result,info = propose(Mesh(world,local),world@inv,world@end@inv)
            self.assertEqual(info['step'],.15)
            expected = end.copy()
            expected[2,3] -= .15
            np.testing.assert_allclose(result,world@expected@inv,atol=1e-10)
