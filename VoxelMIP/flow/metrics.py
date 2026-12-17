"""Losses and evaluations for contact pretraining and upper-to-lower flow."""
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from bitedata.metrics import contact_metrics
from .cache import LABEL
from .network import degrees


def pre_loss(model,batch):
    x,y,q,valid,clip = batch
    with torch.autocast('cuda'):
        logits,axes = model(x)
    occ = x.bool()
    pred,target = logits[occ], y[occ]
    prob = pred.sigmoid()
    bce = F.binary_cross_entropy_with_logits(pred,target)
    dice = 1-(2*(prob*target).sum()+1)/(prob.sum()+target.sum()+1)
    # Continuous first two columns of canonical-to-input orientation.
    gt = q.mT[:,:2]
    loss_rot = ((axes-gt).square().sum((1,2))*valid).sum()/valid.sum().clamp_min(1)/4
    with torch.no_grad():
        a,b = axes.unbind(1)
        a = F.normalize(a,dim=-1)
        c = F.normalize(torch.linalg.cross(a,b),dim=-1)
        r = torch.stack([a,torch.linalg.cross(c,a),c],2)
        angle = degrees(r@q.mT)
        p,g = prob>.5,target>=.5
        stats = torch.stack([(p&g).sum(),p.sum(),g.sum(),(valid*angle).sum(),valid.sum(),clip.sum()])
    return bce+dice+loss_rot,stats


def flow_loss(model,b):
    pred = model(b['x'],b['rt'],b['tt'],b['time'])
    err = (pred-b['v']).square()
    return err[:,:3].mean()+err[:,3:].mean()


def transform(r,t,p):
    return p@r.mT+t[:,None]


def pose_metrics(b,r,t):
    lower,upper = b['pts'].unbind(1)
    truth = transform(b['r'],b['t'],upper)
    estimate = transform(r,t,upper)
    diff = estimate-truth
    low_err = (lower-t[:,None])@r-(lower-b['t'][:,None])@b['r']
    return torch.stack([degrees(r@b['r'].mT),(t-b['t']).norm(dim=1),
                        diff.square().sum(2).mean(1).sqrt(),diff.norm(dim=2).mean(1),
                        low_err.norm(dim=2).mean(1),b['clip']],1)


def summarize(a):
    return dict(rot_deg=a[:,0].mean(),rot_median=np.median(a[:,0]),trans_mm=a[:,1].mean(),
                rmse_mm=a[:,2].mean(),rmse_median=np.median(a[:,2]),upper_mm=a[:,3].mean(),
                lower_mm=a[:,4].mean(),p95_lower=np.percentile(a[:,4],95),
                rmse_lt2=(a[:,2]<2).mean(),rmse_lt5=(a[:,2]<5).mean(),
                rot_gt90=(a[:,0]>90).mean(),clipped=float(a[:,5].sum()))


@torch.no_grad()
def evaluate(net,data,ids,seed,bs,pre,steps=20,mode='mix',out=None):
    net.eval()
    values,poses,contacts,latencies = [],[],[],[]
    for start in range(0,len(ids),bs):
        sub = ids[start:start+bs]
        if pre:
            _,stats = pre_loss(net,data.stage1(sub,seed))
            values.append(stats)
            continue
        b = data.flow(sub,seed,mode)
        if out:
            torch.cuda.synchronize()
            tic = time.perf_counter()
        r,t = net.solve(b['x'],b['r0'],b['t0'],steps)
        if out:
            torch.cuda.synchronize()
            latencies.append((time.perf_counter()-tic)/len(sub))
        if not torch.isfinite(t).all() or not ((torch.linalg.det(r)-1).abs()<1e-4).all():
            raise RuntimeError('Invalid pose')
        values.append(pose_metrics(b,r,t))
        if out:
            poses.append(torch.cat([r.flatten(1),t,b['r'].flatten(1),b['t']],1).cpu().numpy())
            if mode=='mix':
                pred = transform(r,t,b['pts'][:,1]).cpu().numpy()
                target = transform(b['r'],b['t'],b['pts'][:,1]).cpu().numpy()
                for k,i in enumerate(sub):
                    with np.load(LABEL/(data.names[i]+'.npz')) as z:
                        normals = z['l_n'] @ b['a'][k,0].cpu().numpy().T
                    low = b['pts'][k,0].cpu().numpy()
                    row = {}
                    for tag,up in [('pred',pred[k]),('gt',target[k])]:
                        metrics = contact_metrics(low,normals,up,scale=1.)
                        row.update({tag+'_'+key:v for key,v in metrics.items()})
                    contacts.append(row)
    if pre:
        tp,p,g,angle,n,clip = torch.stack(values).sum(0).cpu().numpy().astype(float)
        f1 = 2*tp/max(p+g,1)
        return dict(f1=f1,dice=f1,rot_deg=angle/max(n,1),score=1-f1+angle/max(n,1)/180,
                    valid=float(n),clipped=clip)
    a = torch.cat(values).cpu().numpy().astype(float)
    result = summarize(a)
    if out:
        out.mkdir(exist_ok=True)
        np.savez(out/'results.npz',poses=np.concatenate(poses),metrics=a,ids=ids,
                 names=np.asarray(data.names)[ids],seed=seed)
        result['seconds_per_pair'] = float(np.mean(latencies))
        if contacts:
            for key in contacts[0]:
                val = np.array([item[key] for item in contacts])
                result[key] = float(np.nanmedian(val)) if np.isfinite(val).any() else None
        (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result
