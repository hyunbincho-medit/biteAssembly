"""Voxel-only shared residual encoder, pretraining decoder and conditional rigid flow."""
import math
import torch
from torch import nn
from torch.nn import functional as F

FOV = 160.
SCALE = 50.


def exp_so3(w):
    """Left action for column vectors. w is an axis-angle in radians."""
    a, b, c = w.float().unbind(-1)
    z = torch.zeros_like(a)
    k = torch.stack([z,-c,b,c,z,-a,-b,a,z],-1).reshape(-1,3,3)
    theta = w.float().norm(dim=-1)[:,None,None]
    eye = torch.eye(3, device=w.device)
    return eye + torch.sinc(theta/math.pi)*k + .5*torch.sinc(theta/(2*math.pi)).square()*(k@k)


def degrees(r):
    return torch.rad2deg(torch.acos(((r.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1)))


def warp(x, r, t):
    """Sample the original upper on the lower grid. Forward map x -> R x + t (mm)."""
    ri = r.mT
    offset = -(ri @ t.unsqueeze(-1))*(2/FOV)
    grid = F.affine_grid(torch.cat([ri,offset],2), x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)


def conv(i, o, k=3, s=1, active=True):
    layers = [nn.Conv3d(i,o,k,s,k//2,bias=False), nn.GroupNorm(8,o)]
    if active:
        layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class Block(nn.Module):
    def __init__(self,i,o,s=1):
        super().__init__()
        self.body = nn.Sequential(conv(i,o,s=s), conv(o,o,active=False))
        self.skip = nn.Identity() if i==o and s==1 else conv(i,o,1,s,False)

    def forward(self,x):
        return F.silu(self.body(x)+self.skip(x))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = conv(1,16)
        self.stages = nn.ModuleList(nn.Sequential(Block(i,o,2),Block(o,o))
                                    for i,o in [(16,16),(16,32),(32,64),(64,128)])

    def forward(self,x):
        x = self.stem(x.contiguous(memory_format=torch.channels_last_3d))
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class Pretrain(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decode = nn.ModuleList([conv(192,64), conv(96,32), conv(48,16)])
        self.contact = nn.ConvTranspose3d(16,1,2,2)
        self.frame = nn.Sequential(nn.AdaptiveAvgPool3d(3), nn.Flatten(), nn.Linear(3456,256),
                                   nn.SiLU(),nn.Linear(256,6))

    def forward(self,x):
        levels = self.encoder(x)
        y = levels[-1]
        rot = self.frame(y).float().reshape(-1,2,3)
        for layer,skip in zip(self.decode,reversed(levels[:-1])):
            y = layer(torch.cat([F.interpolate(y,scale_factor=2),skip],1))
        return self.contact(y).float(), rot


class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.f24 = nn.Sequential(conv(64,32,1),Block(32,32))
        self.f12 = nn.Sequential(conv(160,64,1),Block(64,64))
        self.f6 = nn.Sequential(conv(320,128,1),Block(128,128))
        self.embed = nn.Sequential(nn.Linear(21,128),nn.SiLU(),nn.Linear(128,256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool3d(3),nn.Flatten(),
                                  nn.Linear(3456,384),nn.SiLU(),nn.Linear(384,6))

    def velocity(self, lower, upper, r, t, time):
        # Re-encode after warping. Scalar CNN channels need not transform as vectors.
        moved = warp(upper,r,t)
        with torch.autocast('cuda',enabled=upper.is_cuda):
            u24,u12,u6 = self.encoder(moved)[1:]
            l24,l12,l6 = lower
            a = self.f24(torch.cat([l24,u24],1))
            b = self.f12(torch.cat([l12,u12,F.avg_pool3d(a,2)],1))
            h = self.f6(torch.cat([l6,u6,F.avg_pool3d(b,2)],1))
        phase = time*time.new_tensor([1,2,4,8])*math.pi
        state = torch.cat([time,phase.cos(),phase.sin(),r.flatten(1),t/SCALE],1)
        gain,bias = self.embed(state).chunk(2,1)
        h = h.float()*(1+gain[:,:,None,None,None])+bias[:,:,None,None,None]
        return self.head(h)

    def reference(self, x):
        with torch.autocast('cuda',enabled=x.is_cuda):
            return self.encoder(x)[1:]

    def forward(self,x,r,t,time):
        return self.velocity(self.reference(x[:,:1]),x[:,1:],r,t,time)

    @torch.no_grad()
    def solve(self,x,r,t,steps=20):
        lower = self.reference(x[:,:1])
        for i in range(steps):
            velocity = self.velocity(lower,x[:,1:],r,t,x.new_full((len(x),1),i/steps))
            r = exp_so3(velocity[:,3:]/steps) @ r
            t = t + velocity[:,:3]*(SCALE/steps)
        return r,t
