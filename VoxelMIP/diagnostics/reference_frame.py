"""Hold the physical pose fixed and vary only the reference grid. No training or test access."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from VoxelMIP.flow.cache import N, SEED, sha, pose_rng
from VoxelMIP.flow.data import Data, voxelize
from VoxelMIP.flow.metrics import pose_metrics, summarize
from VoxelMIP.flow.network import degrees
from VoxelMIP.followup.protocol import read,write
from VoxelMIP.followup.trial import load_model


def task(b,g,d,lower):
    """Change lower coordinates by p' = g p + d. Upper, physical target and initial state are unchanged."""
    c = dict(b)
    for r,t in [('r','t'),('r0','t0')]:
        c[r] = g@b[r]
        c[t] = (g@b[t][:,:,None]).squeeze(-1)+d
    c['pts'] = b['pts'].clone()
    c['pts'][:,0] = b['pts'][:,0]@g.mT+d[:,None]
    vol,clip = voxelize((lower@g.mT+d[:,None])[:,None])
    c['clip'] = clip
    c['x'] = torch.cat([vol,b['x'][:,1:]],1)
    return c


def quantify(b,r,t):
    up = b['pts'][:,1]
    err = up@(r-b['r']).mT + (t-b['t'])[:,None]
    center = err.mean(1)
    return torch.stack([center.square().sum(1),(err-center[:,None]).square().sum(2).mean(1)],1)


@torch.no_grad()
def check(data,folder,weights,raw):
    folder.mkdir(exist_ok=True)
    if (folder/'summary.json').exists():
        return
    model = load_model(weights).eval()
    ids = np.arange(data.n,len(data.names))
    rng = [pose_rng(data.names[i]+':reference',SEED) for i in ids]
    random = data.tensor(np.stack([Rotation.random(random_state=g).as_matrix() for g in rng]))
    shift = data.tensor([g.uniform(-10,10,3) for g in rng])
    zero = torch.zeros_like(shift)
    eye = torch.eye(3,device='cuda').expand_as(random)
    y = eye.new_tensor([[0,0,1],[0,1,0],[-1,0,0]]).expand_as(eye)
    x = eye.new_tensor([[1,0,0],[0,0,-1],[0,1,0]]).expand_as(eye)
    angles = np.stack([np.array([1,0,0])*np.deg2rad(15) for _ in ids])
    tilt = data.tensor(Rotation.from_rotvec(angles).as_matrix())
    actions = [('baseline',eye,zero),('shift',eye,shift),('vertical90',y,zero),
               ('tilt15',tilt,zero),('tilt90',x,zero),('so3',random,zero),('so3_shift',random,shift)]
    stats = {}
    for name,action,offset in actions:
        values,residuals,components = [],[],[]
        for j in range(0,len(ids),4):
            sub = ids[j:j+4]
            b = data.flow(sub,SEED)
            g = action[j:j+4]
            d = offset[j:j+4]
            lower = data.tensor(data.p[sub,0,:N])
            c = task(b,g,d,lower)
            if name=='baseline':
                assert torch.equal(b['x'],c['x'])
            r,t = model.solve(c['x'],c['r0'],c['t0'])
            values.append(pose_metrics(c,r,t))
            components.append(quantify(c,r,t))
            pred = data.tensor(raw['poses'][j:j+4,:9]).reshape(-1,3,3)
            residuals.append(degrees(r@(g@pred).mT))
        a = torch.cat(values).cpu().numpy().astype(float)
        comp = torch.cat(components).cpu().numpy().astype(float)
        np.testing.assert_allclose(comp.sum(1),a[:,2]**2,rtol=1e-4,atol=1e-4)
        if name=='baseline':
            np.testing.assert_allclose(a[:,:5],raw['metrics'][:,:5],atol=.06)
        err = a[:,2]-raw['metrics'][:,2]
        ci = np.quantile(np.random.default_rng(SEED).choice(err,(10000,len(err))).mean(1),[.025,.975])
        stats[name] = dict(**summarize(a),delta=float(err.mean()),ci=ci.tolist(),
                           consistency_median=float(torch.cat(residuals).median()),
                           center_sse_share=float(comp[:,0].sum()/comp.sum()),
                           center_case_median=float(np.median(np.sqrt(comp[:,0]))))
        np.savez(folder/(name+'.npz'),metrics=a,squared=comp)
        print(name,stats[name],flush=True)
    result = dict(weights=sha(weights),script=sha(__file__),scores=stats)
    write(folder/'summary.json',result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--round',type=Path)
    args = parser.parse_args()
    base = args.run/'flow/full'
    weights = base/'best_combined.pt'
    assert sha(weights)==read(base/'verified.json')['weights']
    data = Data(False)
    paths = [(base/'frame_check',weights,base/'mix/results.npz')]
    if args.round:
        paths = [(args.round/arm/'frame_check',args.round/arm/'full/final.pt',
                  args.round/arm/'eval/mix/results.npz') for arm in ('control','candidate')]
    for folder,weights,saved in paths:
        with np.load(saved) as z:
            assert z['names'].tolist()==data.names[data.n:]
            check(data,folder,weights,dict(metrics=z['metrics'],poses=z['poses']))


if __name__=='__main__':
    main()
