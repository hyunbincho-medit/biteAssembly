"""Use the GARF full validation poses and 8192-point evaluation for VoxelMIP."""
import argparse
import hashlib
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch

from bitedata import POINTS_DIR,SPLIT_CSV
from bitedata.poses import sample_pair,stored_in_pose,pose_rng,apply
from bitedata.metrics import evaluate_pair
from VoxelMIP.flow.data import voxelize
from VoxelMIP.flow.cache import CACHE,N,sha
from VoxelMIP.flow.network import Pretrain
from VoxelMIP.followup.protocol import write
from VoxelMIP.followup.study import plan,active
from VoxelMIP.followup.trial import load_model,budget
from normalize import conditions,restore,test_restore

def example(name):
    with np.load(Path(POINTS_DIR)/(name+'.npz')) as z:
        pair=sample_pair(z,pose_rng(name,0),2500,cut_prob=0.,rot_mode='so3',trans_mm=10.,scale=50.)
        full=stored_in_pose(z,pair,50.)
    with np.load(CACHE/(name+'.npz')) as z:
        x=np.stack([apply(pair[M],z[j][:N].astype(float)+z[j+'_center'])*50
                    for j,M in [('l','N_ref'),('u','N_src')]])
        expected=apply(pair['N_ref'],z['u'][:N].astype(float)+z['u_center'])*50
    np.testing.assert_allclose(apply(full['transform'],x[1]/50)*50,expected,atol=2e-5)
    assert len(full['src_points'])==8192
    return x,full


@torch.no_grad()
def main(run,check):
    test_restore()
    split=pd.read_csv(SPLIT_CSV,encoding='utf-8-sig')
    names=split.loc[split.split=='val','set'].tolist()
    assert len(names)==428
    if check:
        for name in names[:4]:
            example(name)
        print('Common pose replay passed')
        return
    if active():
        raise RuntimeError('GPU occupied')
    weight=plan(run,run/'study')[0]
    orient=run/'pre/full/best_orientation.pt'
    out=run/'matched_v1'/sha(weight)[:12]
    out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():
        return
    budget(out,1800)
    net=load_model(weight).eval()
    pre=Pretrain()
    pre.load_state_dict(torch.load(orient,map_location='cpu',weights_only=True))
    pre.cuda().to(memory_format=torch.channels_last_3d).eval()
    tic=time.time()
    rows={}
    digest=hashlib.sha256()
    for i in range(0,len(names),4):
        budget(out,600)
        batch=names[i:i+4]
        for n in batch:
            digest.update((Path(POINTS_DIR)/(n+'.npz')).read_bytes())
        p,truth=zip(*map(example,batch))
        points=torch.as_tensor(np.stack(p),device='cuda',dtype=torch.float32)
        eye=torch.eye(3,device='cuda').expand(len(batch),3,3)
        zero=points.new_zeros((len(batch),3))
        def record(key,pair):
            r,t=[a.cpu().numpy() for a in pair]
            for idx,g in enumerate(truth):
                mat=np.eye(4)
                mat[:3,:3]=r[idx]
                mat[:3,3]=t[idx]/50
                assert abs(np.linalg.det(mat[:3,:3])-1)<1e-4
                score=evaluate_pair(g,mat,50.)
                rows.setdefault(key,[]).append([score[k] for k in ['rot_err_deg','trans_err_mm','rmse_mm']])
        record('raw_identity',net.solve(voxelize(points)[0],eye,zero))
        for name,q,c,x in conditions(points,pre):
            if name=='both':
                record('normalized_identity',restore(q,c,*net.solve(x,eye,zero)))
        if i%80==0:
            print(i+len(batch),flush=True)
    assert digest.hexdigest()=='a5f755a23afc8ba18a157b423fe25b1971000e1eb1cfaac69db4b3be8ab4cde0'
    scores={}
    for key,v in rows.items():
        a=np.asarray(v)
        assert a.shape==(428,3) and np.isfinite(a).all()
        x=a[:,2]
        scores[key]=dict(mean=x.mean(),median=np.median(x),lt2=int(sum(x<2)),lt5=int(sum(x<5)),
                         rot=a[:,0].mean(),trans=a[:,1].mean(),gt90=int(sum(a[:,0]>90)))
    np.savez(out/'values.npz',**rows)
    write(out/'summary.json',dict(weights=str(weight),sha=sha(weight),orient=sha(orient),split=sha(SPLIT_CSV),
                                  script=sha(__file__),data=digest.hexdigest(),scores=scores,seconds=time.time()-tic))
    print(scores)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    main(args.run,args.check)
