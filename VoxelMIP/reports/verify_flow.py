"""Verify the best validation result and measure response to a further 90 degree yaw."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from VoxelMIP.flow.cache import SEED,DATA,N,sha
from VoxelMIP.flow.data import Data,voxelize
from VoxelMIP.flow.metrics import summarize
from VoxelMIP.flow.network import Flow,degrees


def projections(rows):
    parts = ['<html><meta charset="utf-8"><title>Flow validation</title>',
             '<h1>Lower (blue), recorded upper (green), estimated upper (orange)</h1>']
    for index,err,low,target,est in rows:
        parts.append(f'<h2>Validation row {index+1} · upper RMSE {err:.2f} mm</h2>')
        for x,y in [(0,1),(2,1),(0,2)]:
            parts.append('<svg width="400" height="340" viewBox="-72 -61 144 122">')
            for pts,color in [(low,'#2067bf'),(target,'#11834f'),(est,'#d75114')]:
                path = ''.join(f'M{p[x]:.2f} {-p[y]:.2f}h.18' for p in pts[::3])
                parts.append(f'<path stroke="{color}" stroke-opacity=".6" stroke-width=".55" d="{path}"/>')
            parts.append('</svg>')
    return ''.join(parts)+'</html>'


@torch.no_grad()
def main(folder):
    path = folder/'flow/full'
    saved = np.load(path/'mix/results.npz')
    summary = json.loads((path/'finished.json').read_text())
    base = saved['metrics']
    assert abs(base[:,2].mean()-summary['best']['combined'][0])<.02
    data = Data(False)
    assert saved['names'].tolist()==data.names[data.n:]
    model = Flow().cuda().to(memory_format=torch.channels_last_3d).eval()
    weights = path/'best_combined.pt'
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    table = pd.read_csv(DATA/'align_transforms_all.csv',index_col='set').loc[saved['names']]
    fields = [f'lower_m{i}{j}' for i in range(3) for j in range(3)]
    q = data.tensor(table[fields].to_numpy().reshape(-1,3,3))
    y = q.new_tensor([[0,0,1],[0,1,0],[-1,0,0]])
    action = q.mT @ y @ q
    order = np.argsort(base[:,2])
    picks = [order[0],order[len(order)//2],*order[-5:]]
    rows,tracking = [],[]
    tic = time.perf_counter()
    for i in range(0,len(base),4):
        ids = saved['ids'][i:i+4]
        poses = data.tensor(saved['poses'][i:i+4])
        r,t = poses[:,:9].reshape(-1,3,3),poses[:,9:12]
        b = data.flow(ids,SEED)
        torch.testing.assert_close(poses[:,12:21].reshape(-1,3,3),b['r'])
        torch.testing.assert_close(poses[:,21:],b['t'])
        if i==0:
            rr,tt = model.solve(b['x'],b['r0'],b['t0'])
            torch.testing.assert_close(r,rr,atol=.005,rtol=.001)
            torch.testing.assert_close(t,tt,atol=.05,rtol=.001)
        for j in range(len(ids)):
            if i+j in picks:
                low,up = b['pts'][j].unbind()
                est = up@r[j].T+t[j]
                truth = up@b['r'][j].T+b['t'][j]
                rows.append((i+j,base[i+j,2],*[p.cpu().numpy() for p in [low,truth,est]]))
        u = b['a'][:,1]
        g = u @ action[i:i+4] @ u.mT
        d = b['d'][:,1]
        # x' = G x + e. Transform both initial and predicted maps by right composition.
        e = d-(g@d[:,:,None]).squeeze(-1)
        new_r0 = b['r0']@g.mT
        new_t0 = b['t0']-(new_r0@e[:,:,None]).squeeze(-1)
        p = data.tensor(data.p[ids,1,:N])@(g@u).mT+d[:,None]
        up,clip = voxelize(p[:,None])
        rr,tt = model.solve(torch.cat([b['x'][:,:1],up],1),new_r0,new_t0)
        tracking.append(torch.stack([degrees(rr@r.mT),degrees(rr@g@r.mT),clip],1).cpu().numpy())
    track = np.concatenate(tracking)
    results = dict(weights=sha(weights),sample_count=len(base),best_epoch=summary['best']['combined'][1],
                   validation=summarize(base),yaw_response=float(np.median(track[:,0])),
                   yaw_residual=float(np.median(track[:,1])),clipped_points=int(track[:,2].sum()),
                   seconds=time.perf_counter()-tic)
    (path/'review.html').write_text(projections(sorted(rows,key=lambda row:row[1])))
    np.save(path/'yaw.npy',track)
    (path/'verified.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    print(results)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    main(parser.parse_args().folder)
