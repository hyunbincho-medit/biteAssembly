import unittest
import math
import torch
import numpy as np
from .data import random_pose,voxelize
from .network import exp_so3,warp,Flow,Pretrain,SCALE


class Geometry(unittest.TestCase):
    def test_path(self):
        w = torch.tensor([[0.,0,0],[math.pi,0,0],[0,1.,.5],[0,0,-math.pi/2]])
        r = exp_so3(w)
        rot = torch.eye(3).expand_as(r)
        shift = torch.zeros_like(w)
        for _ in range(20):
            rot = exp_so3(w/20)@rot
            shift = shift+(w/SCALE)*(SCALE/20)
        torch.testing.assert_close(shift,w)
        torch.testing.assert_close(rot,r,rtol=1e-5,atol=3e-6)
        torch.testing.assert_close(torch.linalg.det(rot),torch.ones(len(w)))

    def test_direction(self):
        for mode in ['mix','independent',0,1,2,3]:
            a,d,w,_ = random_pose('synthetic',2026,mode)
            r = exp_so3(torch.tensor(w[None]))[0].numpy()
            p = np.array([3.,-1.,9.])
            delta = np.array([4.,7.,1.])
            u = a[1]@p+d[1]
            l = a[0]@(p+delta)+d[0]
            t = d[0]+a[0]@delta-r@d[1]
            np.testing.assert_allclose(r@u+t,l,atol=5e-6)
            np.testing.assert_allclose(r.T@(l-t),u,atol=5e-6)

    def test_warp(self):
        x = torch.zeros(1,1,16,16,16)
        x[0,0,6,3,5] = 1
        r = exp_so3(torch.tensor([[0.,0.,math.pi/2]]))
        y = warp(x,r,torch.tensor([[10.,0.,0.]]))
        self.assertAlmostEqual(y[0,0,6,5,13].item(),1.,places=5)
        torch.testing.assert_close(warp(y,r.mT,torch.tensor([[0.,10.,0.]])),x,atol=1e-5,rtol=1e-5)

    def test_labels(self):
        p = torch.tensor([[[[0.,0,0],[0.,0,0],[100.,0,0]]]])
        x,y,n = voxelize(p,torch.tensor([[[1.,0,1]]]))
        self.assertEqual((x.sum(),y.sum(),n.item()),(1,.5,1))
        self.assertTrue(torch.equal(x,voxelize(p)[0]))

    @unittest.skipUnless(torch.cuda.is_available(),'GPU smoke')
    def test_networks(self):
        for pre in [True,False]:
            m = (Pretrain() if pre else Flow()).cuda().to(memory_format=torch.channels_last_3d)
            x = (torch.rand((2,2,96,96,96),device='cuda')>.99).float()
            if pre:
                with torch.autocast('cuda'):
                    out,rot = m(x[:,:1])
                self.assertEqual(out.shape,x[:,:1].shape)
                loss = out.square().mean()+rot.square().mean()
            else:
                v = m(x,torch.eye(3,device='cuda').repeat(2,1,1),x.new_zeros(2,3),x.new_zeros(2,1))
                self.assertEqual(v.shape,(2,6))
                loss = v.square().mean()
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
