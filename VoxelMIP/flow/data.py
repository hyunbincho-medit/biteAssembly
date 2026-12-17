"""Case-keyed train/validation generation and point-to-cell supervision."""
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation

from .cache import DATA,CACHE,LABEL,N,SEED,cases,pose_rng
from .network import FOV, SCALE, exp_so3

SIZE = 96
BINS = [(0,15),(15,45),(45,90),(90,180)]


def voxelize(p, labels=None):
    """Input xyz mm, output ZYX. Exclude out-of-volume points instead of clamping."""
    x,y,z = ((p+FOV/2)*(SIZE/FOV)).floor().long().unbind(-1)
    valid = (x>=0)&(y>=0)&(z>=0)&(x<SIZE)&(y<SIZE)&(z<SIZE)
    index = ((z*SIZE+y)*SIZE+x).masked_fill(~valid,SIZE**3)
    values = p.new_zeros(*p.shape[:2],SIZE**3+1)
    def grid(a):
        return a[:,:,:-1].reshape(*p.shape[:2],SIZE,SIZE,SIZE)
    if labels is None:
        return grid(values.scatter_(2,index,1.)), (~valid).sum((1,2))
    counts = values.scatter_add_(2,index,torch.ones_like(labels,dtype=torch.float32))
    pos = torch.zeros_like(counts).scatter_add_(2,index,labels.float())
    return grid((counts>0).float()),grid(pos/counts.clamp_min(1)),(~valid).sum((1,2))


def random_pose(name,seed,mode):
    rng = pose_rng(name,seed)
    if mode=='independent':
        l = Rotation.random(random_state=rng)
        u = Rotation.random(random_state=rng)
        shift = rng.uniform(-10,10,(2,3))
    else:
        index = rng.choice(4,p=[.25,.25,.2,.3]) if mode=='mix' else int(mode)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = rng.uniform(*BINS[index])
        l,u = Rotation.identity(), Rotation.from_rotvec(axis*np.deg2rad(angle))
        shift = np.stack([np.zeros(3),rng.uniform(-10,10,3)])
    return np.stack([l.as_matrix(),u.as_matrix()]),shift,(l*u.inv()).as_rotvec(),rng.random()


class Data:
    def __init__(self,pre,device='cuda'):
        table = cases()
        self.names = []
        self.device = device
        self.pre = pre
        for part in ('train','val'):
            names = table.index[table.split==part].tolist()
            self.names.extend(pose_rng(part,SEED).permutation(names).tolist())
            if part=='train':
                self.n = len(names)
        count = len(self.names)
        self.p = np.empty((count,2,N+8192,3),np.float32)
        self.c = np.empty((count,2,3),np.float64)
        if pre:
            self.contact = np.empty((count,2,N),bool)
            table = pd.read_csv(DATA/'align_transforms_all.csv',index_col='set').loc[self.names]
            self.q = np.empty((count,2,3,3))
            self.valid = np.empty((count,2),bool)
            for j,key in enumerate(('lower','upper')):
                cols = [f'{key}_m{a}{b}' for a in range(3) for b in range(3)]
                q = table[cols].to_numpy().reshape(-1,3,3)
                good = np.isfinite(q).all((1,2)) & (table['score_'+key].to_numpy()>=.2)
                good &= np.abs(np.linalg.det(q)-1)<.01
                q[~good] = np.eye(3)
                self.q[:,j] = Rotation.from_matrix(q).inv().as_matrix()
                self.valid[:,j] = good
            print('orientation supervision fraction',self.valid.mean(),flush=True)
        for i,name in enumerate(self.names):
            with np.load(CACHE/(name+'.npz')) as z:
                for j,key in enumerate('lu'):
                    self.p[i,j] = z[key]
                    self.c[i,j] = z[key+'_center']
            if pre:
                with np.load(LABEL/(name+'.npz')) as z:
                    for j,key in enumerate('lu'):
                        self.contact[i,j] = z[key]

    def tensor(self,a):
        return torch.as_tensor(np.asarray(a),device=self.device,dtype=torch.float32)

    def stage1(self,ids,seed):
        idx,j = np.divmod(ids,2)
        rot = [Rotation.random(random_state=pose_rng(self.names[i]+str(k),seed)).as_matrix()
               for i,k in zip(idx,j)]
        p = self.tensor(self.p[idx,j,:N]) @ self.tensor(rot).mT
        x,y,clip = voxelize(p[:,None],self.tensor(self.contact[idx,j])[:,None])
        return x,y,self.tensor(np.stack(rot)@self.q[idx,j]),self.tensor(self.valid[idx,j]),clip

    def flow(self,ids,seed,mode='mix'):
        a,d,w,time = map(lambda seq:self.tensor(np.stack(seq)),
                         zip(*(random_pose(self.names[i],seed,mode) for i in ids)))
        pts = self.tensor(self.p[ids]) @ a.mT + d[:,:,None]
        vox,clip = voxelize(pts[:,:,:N])
        r = a[:,0] @ a[:,1].mT
        delta = self.tensor(self.c[ids,1]-self.c[ids,0])
        t = d[:,0]+(a[:,0]@delta[...,None]-r@d[:,1,:,None]).squeeze(-1)
        # Independent initial pose prevents reading the target from T_t and time.
        starts = [pose_rng(self.names[i]+':flow',seed) for i in ids]
        r0 = Rotation.from_quat(np.stack([gen.normal(size=4) for gen in starts]))
        t0 = self.tensor([gen.uniform(-10,10,3) for gen in starts])
        w = self.tensor((Rotation.from_rotvec(w.cpu().numpy())*r0.inv()).as_rotvec())
        r0 = self.tensor(r0.as_matrix())
        velocity = torch.cat([(t-t0)/SCALE,w],1)
        time = time[:,None]
        return dict(x=vox,r=r,t=t,v=velocity,time=time,r0=r0,t0=t0,rt=exp_so3(w*time)@r0,tt=t0+(t-t0)*time,
                    pts=pts[:,:,N:],a=a,d=d,clip=clip)
