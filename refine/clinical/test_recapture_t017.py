import unittest
import numpy as np
from .recapture_t017 import choose, sparse


class RecaptureTest(unittest.TestCase):
    def test_eligibility(self):
        for n,a,expected in [(99,5,True),(100,0,False),(0,5.001,False),(0,0,True),(0,np.nan,False)]:
            self.assertEqual(sparse(dict(valid=n,contact_mm2=a)),expected)

    def test_choice(self):
        class Mesh:
            up = np.zeros((120,3))
            def evaluate(self, pose):
                stats = dict(valid=valid,contact_mm2=area,suspected_mm2=0,
                             depth_mm=depth if pose[2,3] else 0)
                return stats,np.arange(120)<contacts,None
        initial = np.eye(4)
        for shift,valid,area,contacts,depth,expected in [
                (8,100,6,18,0,'recapture'),(8.01,100,6,18,0,'motion'),
                (5,99,6,18,0,'unsupported'),(5,100,6,17,0,'unsupported'),
                (5,100,5,18,0,'unsupported'),(5,100,6,18,.51,'penetration')]:
            candidate = np.eye(4)
            candidate[2,3] = shift
            pose,info = choose(Mesh(),initial,initial,candidate)
            self.assertEqual(info['action'],expected)
            self.assertIs(pose,candidate if expected=='recapture' else initial)
        candidate = np.diag([-1.,-1.,1.,1.])
        self.assertEqual(choose(Mesh(),initial,initial,candidate)[1]['action'],'rotation')
