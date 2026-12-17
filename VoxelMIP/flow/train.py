"""Sequential smoke checks, pilot and full training. Resume from complete epochs."""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from .cache import ROOT, DATA, SPLIT_CSV, SEED, sha
from .data import Data
from .network import Flow, Pretrain, exp_so3, SCALE
from .metrics import evaluate, flow_loss, pre_loss


def emit(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)


def save(path,obj):
    tmp = path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)


def scores(pre,val):
    if pre:
        return dict(combined=val['score'],contact=1-val['f1'],orientation=val['rot_deg'])
    return dict(combined=val['rmse_mm'])


def run(data,folder,pre,n,epochs,bs,initial=None,fixed=False,pilot=False):
    folder.mkdir(exist_ok=True)
    done = folder/'finished.json'
    if done.exists():
        return
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = Pretrain() if pre else Flow()
    if initial:
        net.encoder.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True))
    net = net.cuda().to(memory_format=torch.channels_last_3d)
    opt = torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    mult = 2 if pre else 1
    count = n*mult
    val_count = n if fixed else (128 if pilot else 428)
    val = np.arange(val_count*mult)+(0 if fixed else data.n*mult)
    batches = math.ceil(count/bs)
    path = folder/'last.pt'
    best,history,elapsed,start = {},[],0.,0
    print('BEGIN',folder,'params',sum(p.numel() for p in net.parameters()),flush=True)
    if path.exists():
        ck = torch.load(path,map_location='cpu',weights_only=False)
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        scaler.load_state_dict(ck['scaler'])
        rng.bit_generator.state = ck['numpy']
        torch.set_rng_state(ck['cpu'])
        torch.cuda.set_rng_state(ck['gpu'])
        history,best,elapsed,start = ck['history'],ck['best'],ck['seconds'],ck['epoch']
        print('resumed',start,flush=True)
        del ck
    tic = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for ep in range(start,epochs):
        order = rng.permutation(count)
        net.train()
        losses = []
        seed = SEED if fixed else SEED+ep+1
        for j in range(batches):
            ids = order[j*bs:(j+1)*bs]
            progress = (ep*batches+j)/max(1,epochs*batches-1)
            lr = 1e-4 if fixed else 1e-4*(.05+.95*.5*(1+math.cos(math.pi*progress)))
            opt.param_groups[0]['lr'] = lr
            if pre:
                b = data.stage1(ids,seed)
            else:
                b = data.flow(ids,seed)
                if j==0 and ep==0:
                    end = exp_so3(b['v'][:,3:])@b['r0']
                    torch.testing.assert_close(end,b['r'],atol=2e-6,rtol=1e-5)
                    torch.testing.assert_close(b['t0']+SCALE*b['v'][:,:3],b['t'],atol=1e-5,rtol=1e-5)
                if fixed:
                    b['time'] = torch.rand_like(b['time'])
                    b['rt'] = exp_so3(b['v'][:,3:]*b['time'])@b['r0']
                    b['tt'] = b['t0']+SCALE*b['v'][:,:3]*b['time']
            for retry in range(10):
                opt.zero_grad(set_to_none=True)
                loss = pre_loss(net,b)[0] if pre else flow_loss(net,b)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
                if torch.isfinite(norm):
                    scaler.step(opt)
                    scaler.update()
                    break
                scaler.update(new_scale=scaler.get_scale()/2)
            else:
                raise RuntimeError('Repeated nonfinite gradients')
            losses.append(loss.detach().item())
            if (j+1)%100==0 or (ep==0 and j==0):
                print(folder.name,ep+1,j+1,batches,'loss',np.mean(losses),'MiB',
                      round(torch.cuda.max_memory_allocated()/2**20),'s',round(time.monotonic()-tic,1),flush=True)
        record = dict(epoch=ep+1,loss=float(np.mean(losses)),lr=lr,grad=float(norm),
                      peak_MiB=round(torch.cuda.max_memory_allocated()/2**20))
        check = ep+1==epochs or (not fixed and (ep==0 or (ep+1)%5==0))
        if check:
            result = evaluate(net,data,val,SEED,bs,pre)
            record['val'] = result
            for key,score in scores(pre,result).items():
                if key not in best or score<best[key][0]:
                    best[key] = [float(score),ep+1]
                    if not fixed:
                        if pre:
                            save(folder/f'encoder_{key}.pt',net.encoder.state_dict())
                        save(folder/f'best_{key}.pt',net.state_dict())
        record['seconds'] = elapsed+time.monotonic()-tic
        history.append(record)
        if check or not fixed or ep%20==0:
            print(folder.name,record,flush=True)
            emit(folder/'progress.json',dict(last=record,best=best,epochs=epochs))
        if check or not fixed:
            save(path,dict(model=net.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                           numpy=rng.bit_generator.state,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),
                           epoch=ep+1,best=best,history=history,seconds=record['seconds']))
            emit(folder/'curve.json',history)
            if check and not fixed and (ep+1)%5==0:
                snapshot = folder/f'epoch_{ep+1:03d}.pt'
                if not snapshot.exists():
                    os.link(path,snapshot)
    last = history[-1]
    if fixed:
        fresh = evaluate(net,data,val,3026,bs,pre)
        print('new poses',fresh,flush=True)
        emit(folder/'newpose.json',fresh)
        if np.mean([r['loss'] for r in history[-5:]]) >= np.mean([r['loss'] for r in history[:5]]):
            raise RuntimeError('Fixed-pose learning stalled')
    elif pilot:
        first = np.mean([r['loss'] for r in history[:3]])
        final = np.mean([r['loss'] for r in history[-3:]])
        print('Pilot checks',first,final,flush=True)
        if not np.isfinite(final) or final>=first:
            raise RuntimeError('Pilot loss did not decrease. Review before scaling.')
    else:
        net.load_state_dict(torch.load(folder/'best_combined.pt',map_location='cpu',weights_only=True))
        if not pre:
            for mode in ['mix','independent',0,1,2,3]:
                result = evaluate(net,data,val,SEED,bs,False,mode=mode,out=folder/str(mode))
                print('validation',mode,result,flush=True)
    emit(done,dict(last=last,best=best))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--stage',choices=['pre','flow'],required=True)
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--until',choices=['fit','pilot','full'],default='full')
    parser.add_argument('--init',type=Path)
    args = parser.parse_args()
    pre = args.stage=='pre'
    folder = args.run/args.stage
    folder.mkdir(exist_ok=True)
    assert json.loads((args.run/'cache.json').read_text())['records']==3847
    assert (args.run/'tests.log').read_text().strip().endswith('OK')
    meta = dict(command=sys.argv,seed=SEED,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                files={str(p):sha(p) for p in [Path(SPLIT_CSV),DATA/'training_sets.csv',
                    DATA/'align_transforms_all.csv',args.run/'cache.json',*sorted((ROOT/'flow').glob('*.py'))]},
                init=sha(args.init) if args.init else None,train=3419,val=428,steps=20,
                fov=160,size=96,amp='fp16',optimizer='AdamW',lr=1e-4,wd=1e-4,seed_pose=SEED,
                phase=args.stage,batch=args.batch,epochs=100 if pre else 200)
    if (folder/'meta.json').exists():
        prev = json.loads((folder/'meta.json').read_text())
        for key in ['files','init','batch']:
            if meta[key]!=prev[key]:
                raise RuntimeError('Resume mismatch '+key)
    else:
        emit(folder/'meta.json',meta)
        shutil.copytree(ROOT/'flow',folder/'src',ignore=shutil.ignore_patterns('__pycache__'))
    print('loading',args.stage,flush=True)
    data = Data(pre)
    for n,updates in [(1,100),(4,160),(16,200)]:
        ep = math.ceil(updates/math.ceil((2 if pre else 1)*n/args.batch))
        run(data,folder/f'fit{n}',pre,n,ep,args.batch,args.init,fixed=True)
    if args.until=='fit':
        return
    run(data,folder/'pilot',pre,512,20,args.batch,args.init,pilot=True)
    if args.until=='full':
        run(data,folder/'full',pre,3419,100 if pre else 200,args.batch,args.init)
    print('DONE',args.stage,flush=True)


if __name__=='__main__':
    main()
