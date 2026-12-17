"""Paired fine tuning with an unchanged matched continuation. One GPU and one worker."""
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from VoxelMIP.flow.cache import sha
from VoxelMIP.flow.network import Flow, SCALE, exp_so3
from VoxelMIP.flow.metrics import evaluate
from VoxelMIP.flow.train import save
from .protocol import write,read,END,SEEDS,STAGES,paired,accept


class Limit(Exception):
    pass


def budget(path,minimum=1200):
    if END.timestamp()-time.time()<minimum:
        raise Limit('Stopping before 07:00 KST')
    if shutil.disk_usage(path).free < 15*2**30:
        raise Limit('Less than 15 GiB free')


def quarter_turn(b):
    # (x,y,z) -> (y,-x,z) changes the upper input frame. T_s -> T_s G^-1.
    # This is exact on the cubic voxel grid and keeps left angular velocity unchanged.
    g = b['rt'].new_tensor([[0,1,0],[-1,0,0],[0,0,1]])
    x = b['x'].clone()
    x[:,1] = torch.rot90(x[:,1],1,(-2,-1))
    return x,b['rt']@g.T


def objective(model,b,factor):
    pred = model(b['x'],b['rt'],b['tt'],b['time'])
    err = (pred-b['v']).square()
    loss = (3 if factor=='translation' else 1)*err[:,:3].mean()+err[:,3:].mean()
    if factor=='yaw':
        x,rt = quarter_turn(b)
        other = model(x,rt,b['tt'],b['time'])
        loss = loss+F.mse_loss(pred,other)
    if factor in ('rotation','endpoint'):
        remaining = 1-b['time']
        r = exp_so3(remaining*pred[:,3:])@b['rt']
        if factor=='rotation':
            d = r@b['r'].mT
            skew = d-d.mT
            s = torch.linalg.vector_norm(skew.flatten(1),dim=1)/math.sqrt(8)
            c = (d.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2
            loss = loss+torch.atan2(s,c).square().mean()/math.pi
        else:
            t = b['tt']+SCALE*remaining*pred[:,:3]
            diff = b['pts'][:,1,:2048]@(r-b['r']).mT+(t-b['t'])[:,None]
            loss = loss+diff.norm(dim=-1).mean()/SCALE
    return loss


def sample(data,ids,seed,step,factor,fixed):
    mode = 'mix'
    if not fixed and step%2==0:
        mode = {'frame':'independent','large':3,'small':0}.get(factor,'mix')
    b = data.flow(ids,seed,mode)
    if fixed:
        b['time'] = torch.rand_like(b['time'])
    if factor=='late':
        b['time'] = 1-(1-b['time']).square()
    if fixed or factor=='late':
        b['rt'] = exp_so3(b['v'][:,3:]*b['time'])@b['r0']
        b['tt'] = b['t0']+b['v'][:,:3]*SCALE*b['time']
    return b


def load_model(weights):
    net = Flow()
    net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    return net.cuda().to(memory_format=torch.channels_last_3d)


def fit(data,path,parent,factor,seed,n,epochs):
    path.mkdir(exist_ok=True,parents=True)
    summary = path/'done.json'
    if summary.exists():
        return read(summary)
    budget(path)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fixed = n<512
    net = load_model(parent)
    if factor=='freeze':
        net.encoder.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(),lr=3e-5,weight_decay=.0001)
    scaler = torch.amp.GradScaler('cuda',init_scale=1024)
    steps = math.ceil(n/4)
    checkpoint = path/'last.pt'
    rows = []
    if checkpoint.exists():
        ck = torch.load(checkpoint,map_location='cpu',weights_only=False)
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        scaler.load_state_dict(ck['scaler'])
        torch.set_rng_state(ck['cpu'])
        torch.cuda.set_rng_state(ck['gpu'])
        rng.bit_generator.state = ck['numpy']
        rows = ck['rows']
        del ck
    torch.cuda.reset_peak_memory_stats()
    for ep in range(len(rows),epochs):
        budget(path)
        start = time.monotonic()
        net.train()
        order = rng.permutation(n)
        losses = []
        for step in range(steps):
            if step%100==0:
                budget(path,600)
            rate = (ep*steps+step)/max(1,steps*epochs-1)
            opt.param_groups[0]['lr'] = 3e-5 if fixed else 3e-5*(.05+.475*(1+math.cos(rate*math.pi)))
            b = sample(data,order[step*4:step*4+4],seed if fixed else seed+ep+1,step,factor,fixed)
            for retry in range(10):
                opt.zero_grad(set_to_none=True)
                loss = objective(net,b,factor)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss')
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
                if torch.isfinite(norm):
                    scaler.step(opt)
                    scaler.update()
                    break
                scaler.update(new_scale=scaler.get_scale()/2)
            else:
                raise FloatingPointError('Repeated gradient overflow')
            losses.append(loss.detach().item())
        row = dict(epoch=ep+1,loss=float(np.mean(losses)),peak_mib=torch.cuda.max_memory_allocated()/2**20)
        if ep+1==epochs or (not fixed and (ep+1)%5==0):
            ids = np.arange(n) if fixed else np.arange(data.n,data.n+(128 if n==512 else 428))
            row['val'] = evaluate(net,data,ids,seed if fixed else SEEDS[0],4,False)
            if fixed:
                row['newpose'] = evaluate(net,data,ids,seed+900,4,False)
        row['seconds'] = time.monotonic()-start
        rows.append(row)
        if not fixed or ep+1==epochs:
            save(checkpoint,dict(model=net.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                                 cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),
                                 numpy=rng.bit_generator.state,rows=rows))
            write(path/'curve.json',rows)
            if not fixed and (ep+1)%5==0:
                snap = path/f'epoch_{ep+1:03d}.pt'
                if not snap.exists():
                    os.link(checkpoint,snap)
            print(path,ep+1,'loss',row['loss'],'rmse',row.get('val',{}).get('rmse_mm'),flush=True)
    result = dict(last=rows[-1],initial_loss=rows[0]['loss'],seconds=sum(x['seconds'] for x in rows))
    if n>512:
        save(path/'final.pt',net.state_dict())
    write(summary,result)
    return result


def validate(data,path,weights):
    path.mkdir(exist_ok=True,parents=True)
    net = load_model(weights)
    ids = np.arange(data.n,len(data.names))
    values,scores = [],{}
    for name in [*STAGES,'seed3026','seed4026']:
        budget(path,600)
        folder = path/name
        mode = 'mix' if name.startswith('seed') else int(name) if name.isdigit() else name
        seed = int(name[4:]) if name.startswith('seed') else SEEDS[0]
        if not (folder/'metrics.json').exists():
            evaluate(net,data,ids,seed,4,False,mode=mode,out=folder)
        if name in STAGES:
            scores[name] = read(folder/'metrics.json')
        if mode=='mix':
            with np.load(folder/'results.npz') as z:
                assert z['names'].tolist()==data.names[data.n:] and int(z['seed'])==seed
                values.append(z['metrics'])
    return scores,np.stack(values,axis=1)


def conduct(data,path,parent,factor,seed,epochs):
    control,arm = path/'control',path/'candidate'
    result = dict(factor=factor,seed=seed,parent=str(parent),parent_sha=sha(parent),accepted=False)
    for n,updates in [(1,100),(4,160),(16,200)]:
        for folder,variant in [(control,'base'),(arm,factor)]:
            outcome = fit(data,folder/f'fit{n}',parent,variant,seed,n,math.ceil(updates/math.ceil(n/4)))
            if outcome['last']['loss']>outcome['initial_loss']*1.25 and outcome['last']['val']['rmse_mm']>10:
                result.update(reason='Fixed-pose check failed',stage=str(folder/f'fit{n}'))
                return result
    for folder,variant in [(control,'base'),(arm,factor)]:
        fit(data,folder/'pilot',parent,variant,seed,512,20)
    p,q = [read(f/'pilot/done.json')['last']['val'] for f in (control,arm)]
    result.update(pilot_control=p,pilot_trial=q)
    if q['rmse_mm']>1.10*p['rmse_mm']+.25 or q['rot_gt90']>p['rot_gt90']+.05:
        result['reason']='Pilot regression against matched control'
        return result
    budget(path,minimum=5*3600)
    for folder,variant in [(control,'base'),(arm,factor)]:
        fit(data,folder/'full',parent,variant,seed,3419,epochs)
    baseline,parent_array = validate(data,path/'parent',parent)
    ctrl,ctrl_array = validate(data,control/'eval',control/'full/final.pt')
    trial,trial_array = validate(data,arm/'eval',arm/'full/final.pt')
    d1,d2 = paired(trial_array,ctrl_array),paired(trial_array,parent_array)
    keep = accept(d1,ctrl,trial) and accept(d2,baseline,trial)
    result.update(accepted=keep,reason='Paired validation passed' if keep else 'Superiority or tail safety unconfirmed',
                  versus_control=d1,versus_parent=d2,baseline=baseline,control=ctrl,trial=trial)
    return result
