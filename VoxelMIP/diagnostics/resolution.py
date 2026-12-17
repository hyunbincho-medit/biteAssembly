"""Fixed-FOV matched resolution study, isolated process. Validation only."""
import argparse
import fcntl
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from VoxelMIP.flow import data as inputs
from VoxelMIP.flow.network import FOV,warp
from VoxelMIP.flow.cache import sha
from VoxelMIP.flow.metrics import pose_metrics,summarize
from VoxelMIP.followup.protocol import read,write,paired,accept,SEEDS
from VoxelMIP.followup.study import active,plan,now
from VoxelMIP.followup.trial import fit,validate,load_model,budget

SIZES=(96,128,160)
SEED=181217


def geometry(size):
    inputs.SIZE=size
    spacing=FOV/size
    xyz=(torch.tensor([[2,3,5],[7,11,17]],dtype=torch.float32)+.5)*spacing-FOV/2
    x,clip=inputs.voxelize(xyz.reshape(1,1,2,3))
    assert x.shape==(1,1,size,size,size) and x.sum()==2 and clip.item()==0
    assert x[0,0,5,3,2]==1 and x[0,0,17,11,7]==1
    shift=torch.tensor([[spacing,0.,0.]])
    y=warp(x,torch.eye(3)[None],shift)
    torch.testing.assert_close(y,x.roll(1,-1),atol=5e-5,rtol=1e-5)
    print('grid and +x shift checked',size,spacing,flush=True)


@torch.no_grad()
def identity(data,folder,weights):
    out=folder/'identity.npz'
    if not out.exists():
        model=load_model(weights).eval()
        ids=np.arange(data.n,len(data.names))
        vals=[]
        for seed in SEEDS:
            a=[]
            for j in range(0,len(ids),4):
                budget(folder,900)
                b=data.flow(ids[j:j+4],seed)
                x=b['x']
                r,t=model.solve(x,torch.eye(3,device='cuda').expand(len(x),3,3),torch.zeros_like(b['t0']))
                a.append(pose_metrics(b,r,t))
            vals.append(torch.cat(a).cpu().numpy().astype(float))
        np.savez(out,values=np.stack(vals,axis=1))
    with np.load(out) as z:
        values=z['values']
    assert values.shape==(428,len(SEEDS),6) and np.isfinite(values).all()
    return summarize(values.reshape(-1,6)),values


def study(run,root):
    parent,_,_,options=plan(run,run/'study')
    if options or active():
        print('GPU or study not ready',flush=True)
        return
    budget(root,3*3600)
    meta=root/'meta.json'
    source=read(run/'flow/meta.json')
    for p,h in source['files'].items():
        assert sha(p)==h,p
    paths=[Path(__file__),*Path('VoxelMIP/flow').glob('*.py'),*Path('VoxelMIP/followup').glob('*.py')]
    hashes={str(p):sha(p) for p in paths}
    if meta.exists():
        saved=read(meta)
        assert saved['sha']==sha(parent) and hashes==saved['hashes']
    else:
        write(meta,dict(started=now(),weights=str(parent),sha=sha(parent),seed=SEED,sizes=SIZES,
                        fov=FOV,epochs=40,train=3419,val=428,batch=4,base=source,eval_seeds=SEEDS,
                        git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                        argv=sys.argv,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                        cuda=torch.version.cuda,hashes=hashes))
        for p in paths:
            dest=root/'src'/p
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,dest)
    data=inputs.Data(False)
    matched={}
    pilots={}
    for n in SIZES:
        geometry(n)
        folder=root/str(n)
        folder.mkdir(exist_ok=True)
        for count,steps in [(1,100),(4,160),(16,200)]:
            a=fit(data,folder/f'fit{count}',parent,'base',SEED,count,math.ceil(steps/math.ceil(count/4)))
            if a['last']['loss']>1.25*a['initial_loss'] and a['last']['val']['rmse_mm']>10:
                write(folder/'halt.json',dict(reason='fixed pose regression',count=count))
                break
        else:
            result=fit(data,folder/'pilot',parent,'base',SEED,512,20)
            pilots[n]=result['last']['val']
            if n!=96 and (pilots[n]['rmse_mm']>pilots[96]['rmse_mm']*1.5+.25 or
                          pilots[n]['rot_gt90']>pilots[96]['rot_gt90']+.1):
                write(folder/'halt.json',dict(reason='large pilot regression',metrics=pilots[n]))
                continue
            matched[n]=folder
        if 96 not in matched:
            raise RuntimeError('No control')
    write(root/'pilots.json',pilots)
    for n,folder in matched.items():
        inputs.SIZE=n
        budget(folder,3600)
        result=fit(data,folder/'full',parent,'base',SEED,3419,40)
        weights=folder/'full/final.pt'
        scores,arrays=validate(data,folder/'eval',weights)
        fixed,values=identity(data,folder,weights)
        report=dict(size=n,spacing=FOV/n,seconds=result['seconds'],peak_mib=result['last']['peak_mib'],
                    scores=scores,identity=fixed,finished=now(),weights=sha(weights))
        if n==96:
            base_scores,base_array,base_fixed=scores,arrays,values
        else:
            d=paired(arrays,base_array)
            report.update(versus_96=d,identity_versus_96=paired(values,base_fixed),
                          passed=accept(d,base_scores,scores))
        write(folder/'report.json',report)
        print('Finished',n,scores['mix']['rmse_mm'],fixed['rmse_mm'],flush=True)
    write(root/'done.json',dict(finished=now(),sizes=list(matched)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.check:
        for size in SIZES:
            geometry(size)
    else:
        dest=args.run/'resolution_v1'
        dest.mkdir(exist_ok=True)
        with (dest/'worker.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            study(args.run,dest)
