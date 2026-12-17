"""CPU checks only, independent of the ongoing training runs."""
import unittest
from argparse import Namespace
import numpy as np
import torch
from torch import nn

from VoxelMIP.flow.network import exp_so3,SCALE
from .protocol import END,FACTORS,STAGES,diagnosis,paired,accept
from .trial import objective,quarter_turn,sample


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(13,6)

    def forward(self,x,r,t,s):
        return self.head(torch.cat([r.flatten(1),t,s],1))


class Checks(unittest.TestCase):
    def test_velocity(self):
        torch.manual_seed(14)
        w = torch.randn(4,3)
        x = torch.randn(4,2,4,4,4)
        b = dict(v=torch.randn(4,6),rt=exp_so3(w),x=x,tt=torch.randn(4,3),time=torch.rand(4,1),
                 r=exp_so3(-w),pts=torch.randn(4,2,32,3),t=torch.randn(4,3))
        turned,g = quarter_turn(b)
        self.assertTrue(torch.equal(turned[:,0],x[:,0]))
        p = torch.randn(4,3)
        q = torch.stack([p[:,1],-p[:,0],p[:,2]],1)
        torch.testing.assert_close(g@q[:,:,None],b['rt']@p[:,:,None])
        for key in ['base',*FACTORS]:
            m = Tiny()
            loss = objective(m,b,key)
            loss.backward()
            self.assertTrue(torch.isfinite(loss) and torch.isfinite(m.head.weight.grad).all())
        b['r0'] = b['rt']
        b['t0'] = b['tt']
        result = sample(Namespace(flow=lambda *args:b),[1],1,1,'late',False)
        torch.testing.assert_close(result['tt'],result['t0']+SCALE*result['v'][:,:3]*result['time'])

    def test_choice(self):
        c = np.ones((20,3,6))
        better = paired(c,2*c)
        scores = {k:dict(rmse_mm=5.,rot_gt90=.05,p95_lower=8.,trans_mm=3.,rot_deg=14.,rmse_lt5=.5)
                  for k in STAGES}
        self.assertTrue(accept(better,scores,scores))
        self.assertFalse(accept(paired(2*c,c),scores,scores))
        self.assertEqual(diagnosis(scores,45)[0][0],'yaw')
        scores['independent']['rmse_mm'] = 12.
        self.assertEqual(diagnosis(scores)[0][0],'frame')
        self.assertEqual(END.weekday(),0)
        self.assertEqual(END.hour,7)


if __name__=='__main__':
    unittest.main()
