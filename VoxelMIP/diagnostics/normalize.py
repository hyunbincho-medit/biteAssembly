"""C5 validation only. Surface preparation uses synthetic input geometry alone."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from VoxelMIP.flow.cache import N,sha
from VoxelMIP.flow.data import Data,voxelize
from VoxelMIP.flow.metrics import pose_metrics,summarize
from VoxelMIP.flow.network import Pretrain
from VoxelMIP.followup.protocol import read,write,SEEDS
from VoxelMIP.followup.trial import load_model,budget


def axes_to_rot(axes):
    a,b = axes.unbind(1)
    a = F.normalize(a,dim=-1)
    c = F.normalize(torch.linalg.cross(a,b),dim=-1)
    return torch.stack([a,torch.linalg.cross(c,a),c],2)


def predict_frame(net,points):
    # Average inverse-rotated orientation heads across the 24 proper cube symmetries.
    group = points.new_tensor(Rotation.create_group('O').as_matrix())
    preds = []
    for g in group:
        x,_ = voxelize((points@g.T)[:,None])
        with torch.autocast('cuda'):
            axes = net.frame(net.encoder(x)[-1]).float().reshape(-1,2,3)
        preds.append(axes@g)
    return axes_to_rot(torch.stack(preds).mean(0))


def restore(q,centers,r,t):
    # q maps normalized axes into the input frame, T maps normalized upper to lower.
    rin = q[:,0]@r@q[:,1].mT
    tin = centers[:,0]+(q[:,0]@t[...,None]-rin@centers[:,1,:,None]).squeeze(-1)
    return rin,tin


def test_restore():
    rand = np.random.default_rng(42)
    q = torch.tensor(Rotation.random(8,random_state=rand).as_matrix()).reshape(4,2,3,3)
    r = q[:,0].roll(1,0)
    centers = q.new_tensor(rand.normal(size=(4,2,3)))
    t = centers[:,1].roll(1,0)
    p = q.new_tensor(rand.normal(size=(4,8,3)))
    a,b = restore(q,centers,r,t)
    up = (p-centers[:,1,None])@q[:,1]
    low = (up@r.mT+t[:,None])@q[:,0].mT+centers[:,0,None]
    torch.testing.assert_close(p@a.mT+b[:,None],low)
    torch.testing.assert_close((low-b[:,None])@a,p)
    torch.testing.assert_close(axes_to_rot(r.mT[:,:2]),r)


def conditions(points,pre):
    centers = points.mean(2)
    centered = points-centers[:,:,None]
    q = torch.eye(3,device=points.device).expand(len(points),2,3,3).clone()
    yield 'center',q,centers,voxelize(centered)[0]
    for i,key in enumerate(['lower','both']):
        q[:,i] = predict_frame(pre,centered[:,i])
        assert (torch.linalg.det(q)-1).abs().max()<1e-4
        yield key,q,centers,voxelize(centered@q)[0]


@torch.no_grad()
def evaluate(run,folder,data,net,pre,seed,mode):
    target = folder/f'{seed}_{mode}.json'
    if target.exists():
        return
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    metrics = {}
    def add(key,r,t):
        assert torch.isfinite(t).all() and (torch.linalg.det(r)-1).abs().max()<1e-4
        metrics.setdefault(key,[]).append(pose_metrics(b,r,t))
    ids = np.arange(data.n,len(data.names))
    for j in range(0,len(ids),4):
        budget(folder,900)
        sub = ids[j:j+4]
        b = data.flow(sub,seed,mode)
        # Synthesize raw inputs just as Data.flow does. No GT or poses in preprocessing.
        points = data.tensor(data.p[sub,:,:N])@b['a'].mT+b['d'][:,:,None]
        assert torch.equal(voxelize(points)[0],b['x'])
        eye = torch.eye(3,device=points.device).expand(len(sub),3,3)
        zero = torch.zeros_like(b['t0'])
        add('base',*net.solve(b['x'],b['r0'],b['t0']))
        add('identity',*net.solve(b['x'],eye,zero))
        for key,q,c,x in conditions(points,pre):
            add(key,*restore(q,c,*net.solve(x,b['r0'],b['t0'])))
            if key=='both':
                add('both_identity',*restore(q,c,*net.solve(x,eye,zero)))
    a = {k:torch.cat(v).cpu().numpy().astype(float) for k,v in metrics.items()}
    if seed==2026:
        with np.load(run/'flow/full'/mode/'results.npz') as z:
            np.testing.assert_allclose(a['base'][:,:5],z['metrics'][:,:5],atol=.06)
    scores = {}
    for k,values in a.items():
        delta = values[:,2]-a['base'][:,2]
        ci = np.quantile(np.random.default_rng(2026).choice(delta,(10000,len(ids))).mean(1),[.025,.975])
        scores[k] = dict(**summarize(values),ci=ci.tolist(),delta=float(delta.mean()))
        print(seed,mode,k,round(scores[k]['rmse_mm'],4),flush=True)
    np.savez(target.with_suffix('.npz'),**a)
    write(target,dict(scores=scores,seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20))


def main():
    test_restore()
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if args.check:
        print('round trip passed')
        return
    run = args.run
    folder = run/'normalize_v1'
    folder.mkdir(exist_ok=True)
    budget(folder,3600)
    base = run/'flow/full/best_combined.pt'
    orient = run/'pre/full/best_orientation.pt'
    assert sha(base)==read(run/'flow/full/verified.json')['weights']
    hashes = {str(p):sha(p) for p in [Path(__file__),base,orient,run/'flow/meta.json',run/'pre/meta.json']}
    meta = folder/'meta.json'
    if meta.exists():
        assert read(meta)['hashes']==hashes
    else:
        write(meta,dict(hashes=hashes,argv=sys.argv,seeds=SEEDS,start=time.time(),
                        torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                        git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    net = load_model(base).eval()
    pre = Pretrain()
    pre.load_state_dict(torch.load(orient,map_location='cpu',weights_only=True))
    pre.cuda().to(memory_format=torch.channels_last_3d).eval()
    data = Data(False)
    for seed in SEEDS:
        for mode in ['independent','mix']:
            evaluate(run,folder,data,net,pre,seed,mode)
    write(folder/'done.json',dict(end=time.time()))


if __name__=='__main__':
    main()
