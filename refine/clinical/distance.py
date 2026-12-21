"""E006. Compare sparse and triangle distances on identical upper points."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import resource

import numpy as np
from scipy.spatial import cKDTree
from bitedata.refine import apply, signed
from .batch import available, selected
from .pilot import ROOT, digest, load, save
from .relations import SRC, LEVELS, med
from .surface import Measure
from .verify import read

OUT = ROOT/'E006/distance1'
CONTROL = ROOT/'E004/guard3'


def compare(mesh,low,ln,tree,record):
    pose = np.array(record['pose'])
    q = apply(pose, mesh.up)
    d, j = mesh.lower.closest(q)
    n = mesh.lower.n[j]
    valid = ((d<=2) & mesh.mask & mesh.lower.good[j]
             & (((mesh.un @ pose[:3,:3].T)*n).sum(1)<=-.5))
    s = ((q-mesh.lower.tri[j,0])*n).sum(1)
    contact = valid & (d<=.3)
    prev = record['stats']
    assert int(valid.sum())==prev['valid']
    assert abs(contact.mean()*mesh.area-prev['contact_mm2'])<1e-6
    assert abs((valid & (s<-.5)).mean()*mesh.area-prev['suspected_mm2'])<1e-6
    pd,ps,_ = signed(tree,low,ln,q)
    both = valid & (pd<=2)
    exact_plane = np.abs(s)<=.3
    sparse_contact = (pd<=2) & (np.abs(ps)<=.3)
    def rate(mask,base):
        return float(mask[base].mean()) if base.any() else None
    return dict(valid=int(valid.sum()), near_miss=rate(pd>2,valid),
                distance_mae=np.abs(pd[valid]-d[valid]).mean() if valid.any() else None,
                plane_mae=np.abs(ps[both]-s[both]).mean() if both.any() else None,
                plane_flip=rate(exact_plane!=(np.abs(ps)<=.3),both),
                contact_flip=rate(contact!=sparse_contact,valid),
                pen_flip=rate((s<-.5)!=((pd<=2)&(ps<-.5)),valid),
                missed=rate(~sparse_contact,contact))


def one(job):
    i,pair,hashes,control = job
    dst = OUT/f'{i:04}.json'
    if dst.exists():
        return len(json.loads(dst.read_text())['trials'])==3
    if (ROOT/'STOP').exists() or not available():
        return False
    assert [digest(p) for p in pair]==hashes
    data = load(pair,i)
    low,ln = data[1][1],data[2][1]
    ln = ln/np.linalg.norm(ln,axis=1,keepdims=True)
    mesh,tree = Measure(data,i),cKDTree(low)
    trials = []
    for x in control['trials']:
        if (ROOT/'STOP').exists() or not available():
            return False
        row = {k:compare(mesh,low,ln,tree,x[k]) for k in ('initial','baseline')}
        row.update(level=x['level'],severe=round(x['baseline']['rmse']-x['initial']['rmse'],10)>=1)
        trials.append(row)
    save(dst,dict(trials=trials,rss_kib=resource.getrusage(0).ru_maxrss))
    return True


def main():
    records = read(CONTROL)
    assert len(records)==100
    assert digest(SRC/'manifest.json')==json.loads((CONTROL/'manifest.json').read_text())['source']
    pairs = selected(0,100)
    hashes = json.loads((SRC/'manifest.json').read_text())['inputs']
    config = dict(workers=4,source=digest(CONTROL/'manifest.json'),
                  controls=[digest(CONTROL/f'{i:04}.json') for i in range(100)],
                  code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    meta = OUT/'manifest.json'
    if meta.exists():
        assert json.loads(meta.read_text())==config
    else:
        save(meta,config)
    print(datetime.now(),os.getpid(),digest(meta),flush=True)
    jobs = [(i,p,hashes[i],records[i]) for i,p in enumerate(pairs)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,ok in enumerate(pool.map(one,jobs),1):
            if not ok:
                raise SystemExit(75 if (ROOT/'STOP').exists() else 76)
            print(datetime.now(),i,'/100',flush=True)
    rows = [json.loads((OUT/f'{i:04}.json').read_text()) for i in range(100)]
    summary = {}
    for j,level in enumerate(LEVELS):
        trials = [r['trials'][j] for r in rows]
        assert all(x['level']==level for x in trials)
        for tag,selection in [('all',trials),('severe',[x for x in trials if x['severe']]),
                              ('rest',[x for x in trials if not x['severe']])]:
            summary[f'L{level}_{tag}'] = dict(n=len(selection), **{
                k:{key:med([r[k][key] for r in selection]) for key in trials[0][k]}
                for k in ('initial','baseline')})
    save(OUT/'summary.json',summary)
    save(OUT/'done.json',dict(manifest=digest(meta),finished=str(datetime.now()),n=100,
                               max_worker_rss_kib=max(r['rss_kib'] for r in rows)))


if __name__=='__main__':
    with (OUT/'distance.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
