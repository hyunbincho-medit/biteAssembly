"""Selection-free comparison of inference settings on validation cases only."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from VoxelMIP.flow.cache import N,sha
from VoxelMIP.flow.data import Data
from VoxelMIP.flow.metrics import pose_metrics,summarize
from VoxelMIP.flow.network import Pretrain
from VoxelMIP.followup.protocol import read,write,SEEDS,paired
from VoxelMIP.followup.study import active,plan
from VoxelMIP.followup.trial import load_model,budget
from normalize import conditions,restore,test_restore


def aggregate(items):
    # Softly downweight outliers relative to the medoid using chordal rotation distance.
    r = torch.stack([p[0] for p in items],1)
    t = torch.stack([p[1] for p in items],1)
    dist = torch.cdist(r.flatten(2),r.flatten(2))*15+torch.cdist(t,t)
    ref = dist.sum(2).argmin(1)
    w = 1/(1+(dist[torch.arange(len(r)),ref]/10).square())
    w = w.square()
    w = w/w.sum(1,keepdim=True)
    u,_,vh = torch.linalg.svd((w[:,:,None,None]*r).sum(1))
    u[:,:,2] *= torch.linalg.det(u@vh).sign()[:,None]
    return u@vh,(t*w[:,:,None]).sum(1)


def check():
    test_restore()
    a = torch.tensor(Rotation.random(4,random_state=42).as_matrix())
    b = a[:,:,1]
    r,t = aggregate([(a,b)]*4)
    torch.testing.assert_close(r,a)
    torch.testing.assert_close(t,b)
    r,t = aggregate([(a,b)]*3+[(a.roll(1,0),b+1000)])
    torch.testing.assert_close(r,a,atol=1e-4,rtol=1e-4)
    assert (t-b).abs().max()<.001


@torch.no_grad()
def measure(folder,net,pre,data,seed,mode):
    prefix = folder/f'{mode}_{seed}'
    if prefix.with_suffix('.json').exists():
        return
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    ids = np.arange(data.n,len(data.names))
    metrics,poses = {},{}
    for j in range(0,len(ids),4):
        budget(folder,900)
        sub = ids[j:j+4]
        b = data.flow(sub,seed,mode)
        def add(key,pair):
            r,t = pair
            assert torch.isfinite(t).all() and (torch.linalg.det(r)-1).abs().max()<1e-4
            metrics.setdefault(key,[]).append(pose_metrics(b,r,t))
            poses.setdefault(key,[]).append(torch.cat([r.flatten(1),t],1))
        x = b['x']
        eye = torch.eye(3,device=x.device).expand(len(x),3,3)
        zero = torch.zeros_like(b['t0'])
        add('random',net.solve(x,b['r0'],b['t0']))
        if mode=='independent':
            points = data.tensor(data.p[sub,:,:N])@b['a'].mT+b['d'][:,:,None]
            for key,q,c,x in conditions(points,pre):
                if key=='both':
                    break
            def undo(y):
                return restore(q,c,*y)
        else:
            def undo(y):
                return y
        start = net.solve(x,eye,zero)
        add('identity',undo(start))
        if mode=='mix':
            add('zero_shift',net.solve(x,b['r0'],zero))
            add('zero_rotation',net.solve(x,eye,b['t0']))
        if mode in ('mix','independent'):
            for steps in (5,10,40):
                add(f'identity{steps}',undo(net.solve(x,eye,zero,steps)))
        items = [start]
        for g in Rotation.from_euler('y',[90,180,270],degrees=True).as_matrix():
            items.append(net.solve(x,x.new_tensor(g).expand_as(eye),zero))
        add('four',undo(aggregate(items)))
    torch.cuda.synchronize()
    arrays = {k:torch.cat(v).cpu().numpy().astype(float) for k,v in metrics.items()}
    scores = {k:summarize(a) for k,a in arrays.items()}
    np.savez(prefix.with_suffix('.npz'),**arrays,
             **{'pose_'+k:torch.cat(v).cpu().numpy() for k,v in poses.items()})
    write(prefix.with_suffix('.json'),dict(scores=scores,seconds=time.monotonic()-t0,
                                           peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print(mode,seed,{k:round(v['rmse_mm'],3) for k,v in scores.items()},flush=True)


def collect(folder,mode):
    files = [np.load(folder/f'{mode}_{s}.npz') for s in SEEDS]
    a = {k:np.stack([f[k] for f in files],1) for k in files[0] if not k.startswith('pose_')}
    for f in files:
        f.close()
    return {k:dict(**summarize(x.reshape(-1,6)),vs_random=paired(x,a['random']),
                   vs_identity=paired(x,a['identity'])) for k,x in a.items()}


def main():
    check()
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if args.check:
        print('Geometry and averaging passed')
        return
    run = args.run
    root = run/'study'
    weights,stats,_,options = plan(run,root)
    if options or active():
        print('Wait for completion and idle GPU')
        return
    folder = run/'starts_v1'
    folder.mkdir(exist_ok=True)
    budget(folder,3*3600)
    paths = [Path(__file__),Path(__file__).with_name('normalize.py'),weights,run/'flow/meta.json']
    pre = None
    modes = ['mix']
    if (run/'pre/full/best_orientation.pt').exists():
        paths.append(run/'pre/full/best_orientation.pt')
        pre = Pretrain()
        pre.load_state_dict(torch.load(paths[-1],map_location='cpu',weights_only=True))
        pre.cuda().to(memory_format=torch.channels_last_3d).eval()
        modes.append('independent')
    hashes = {str(p):sha(p) for p in paths}
    meta = folder/'meta.json'
    if meta.exists():
        assert read(meta)['hashes']==hashes
    else:
        write(meta,dict(hashes=hashes,argv=sys.argv,seeds=SEEDS,start=time.time(),
                        torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                        git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    net = load_model(weights).eval()
    data = Data(False)
    for mode in modes:
        for seed in SEEDS:
            measure(folder,net,pre,data,seed,mode)
            if seed==SEEDS[0]:
                metrics = read(folder/f'{mode}_{seed}.json')['scores']['random']
                assert abs(metrics['rmse_mm']-stats[mode]['rmse_mm'])<.02
        write(folder/f'{mode}_summary.json',collect(folder,mode))
    for mode in range(4):
        measure(folder,net,pre,data,SEEDS[0],mode)
    write(folder/'done.json',dict(end=time.time()))


if __name__=='__main__':
    main()
