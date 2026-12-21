"""Disjoint train validation. The plane and GT are used only for evaluation."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import fcntl
import hashlib
import json
import os
import resource
import time

import numpy as np
from bitedata.refine import apply
from .baseline import predict
from .batch import selected, available
from .guard import decide
from .pilot import ROOT, digest, load, perturb, rms, save, table
from .replay import paired
from .surface import Measure
from .verify import read

PARAMS = Path('data/eda_out/clean_all/base_cut_params.csv')
SRC = ROOT/'E003/train100'
OUT = ROOT/'E004/guard3'
LEVELS = (0,4,6)


def frame(row):
    if any(row[k+'_method']=='NONE' for k in ('lower','upper')):
        return None
    n,x = (np.array([float(row[k+'_'+ax]) for ax in 'xyz']) for k in ('n','e1'))
    f = np.column_stack([x, np.cross(n,x), n])
    return f if np.allclose(f.T@f,np.eye(3),atol=1e-4) else None


def metrics(mesh, pose, truth, gt_contact, axes, lower_matrix):
    stats, c, _ = mesh.evaluate(pose)
    overlap = int((c & gt_contact).sum())
    shift = apply(pose,mesh.up) - truth
    components = None
    if axes is not None and gt_contact.any():
        diff = shift[gt_contact] @ lower_matrix[:3,:3].T @ axes
        components = np.sqrt((diff**2).mean(0)).tolist()
    return dict(rmse=rms(apply(pose,mesh.up),truth), pose=pose.tolist(), stats=stats,
                retained=overlap, lost=int(gt_contact.sum())-overlap,
                precision=overlap/int(c.sum()) if c.any() else None,
                recall=overlap/int(gt_contact.sum()) if gt_contact.any() else None,
                directional_rms=components)


def check(job):
    i,paths,checks,plane = job
    p = OUT/f'{i:04}.json'
    if p.exists():
        assert len(json.loads(p.read_text())['trials']) == len(LEVELS)
        return True
    if (ROOT/'STOP').exists() or not available():
        return False
    assert [digest(path) for path in paths] == checks
    start = time.monotonic()
    data = load(paths,i)
    _,(up,low),(un,ln),(u,l) = data
    mesh = Measure(data,i)
    gt = np.linalg.inv(l) @ u
    truth = apply(gt,up)
    stats,contact,_ = mesh.evaluate(gt)
    prev = json.loads((SRC/p.name).read_text())
    assert all(v==prev[k] for k,v in stats.items())
    rng = np.random.default_rng([1704,i])
    dirs = rng.normal(size=(2,3))
    dirs /= np.linalg.norm(dirs,axis=1,keepdims=True)
    trials = []
    for level in LEVELS:
        if (ROOT/'STOP').exists() or not available():
            return False
        initial = perturb(truth.mean(0),level,'both',*dirs) @ gt
        t0 = time.monotonic()
        rule = decide(up,low,un,ln,initial)
        t1 = time.monotonic()
        pred,info = predict(up,low,ln,initial)
        t2 = time.monotonic()
        before,after = (metrics(mesh,m,truth,contact,plane,l) for m in (initial,pred))
        trials.append(dict(level=level,rule=rule,initial=before,baseline=after,
                           decision_sec=t1-t0,baseline_sec=t2-t1,info=info))
    save(p,dict(trials=trials,gt=stats,seconds=time.monotonic()-start,
                rss_kib=resource.getrusage(0).ru_maxrss))
    return True


def med(values):
    valid = [v for v in values if v is not None]
    return dict(n=len(valid),median=np.median(valid,axis=0).tolist() if valid else None)


def summarize(records):
    report = {}
    for j,level in enumerate(LEVELS):
        rows = [r['trials'][j] for r in records]
        assert all(x['level']==level for x in rows)
        initial = [x['initial'] for x in rows]
        baseline = [x['baseline'] for x in rows]
        guard = [x['initial'] if x['rule']['keep'] else x['baseline'] for x in rows]
        out = dict(kept=sum(x['rule']['keep'] for x in rows))
        a,b,c = [np.array([[x['rmse']] for x in items]) for items in (initial,baseline,guard)]
        out['control'] = paired(a,b)
        out['candidate'] = paired(a,c)
        out['vs_control'] = paired(b,c)
        out['timing'] = med([x['decision_sec']+(0 if x['rule']['keep'] else x['baseline_sec']) for x in rows])
        for k,items in [('initial',initial),('baseline',baseline),('guard',guard)]:
            values = {m:med([x[m] for x in items]) for m in ['directional_rms','precision','recall']}
            values.update({m:med([x['stats'][m] for x in items])
                           for m in ['contact_mm2','suspected_mm2','unknown']})
            values['pen_increase'] = sum(x['stats']['suspected_mm2'] > y['stats']['suspected_mm2']
                                         for x,y in zip(items,initial))
            values['loss_increase'] = sum(x['lost']>y['lost'] for x,y in zip(items,initial))
            out[k] = values
        fail = [idx for idx,(x,y) in enumerate(zip(a[:,0],c[:,0]))
                if round(y-x,10)>=1 or round(x,10)<=5<round(y,10)]
        out['severe'] = dict(n=len(fail),pen_increase=sum(
            guard[idx]['stats']['suspected_mm2']>initial[idx]['stats']['suspected_mm2'] for idx in fail),
            loss_increase=sum(guard[idx]['lost']>initial[idx]['lost'] for idx in fail))
        report[f'L{level}'] = out
    return report


def main():
    assert len(read(SRC))==100
    assert hashlib.sha256(PARAMS.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==(
        'abba51f082748df0ade9e1af57ed2d0109b900566951238bf83ce0c3763e22f6')
    params = table(PARAMS)
    files = selected(0,100)
    src = json.loads((SRC/'manifest.json').read_text())
    cfg = dict(source=digest(SRC/'manifest.json'), plane=digest(PARAMS), seed=1704,
               levels=list(LEVELS), n=100, workers=4,
               code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    manifest = OUT/'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==cfg
    else:
        save(manifest,cfg)
    print(datetime.now(), os.getpid(), 'guard3', digest(manifest), flush=True)
    jobs = [(i,pair,src['inputs'][i],frame(params[pair[0].parent.name])) for i,pair in enumerate(files)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,ok in enumerate(pool.map(check,jobs),1):
            if not ok:
                raise SystemExit(75 if (ROOT/'STOP').exists() else 76)
            print(datetime.now(),i,'/100',flush=True)
    rows = [json.loads((OUT/f'{i:04}.json').read_text()) for i in range(100)]
    save(OUT/'summary.json',summarize(rows))
    save(OUT/'done.json',dict(n=100,finished=str(datetime.now()),manifest=digest(manifest),
                               max_worker_rss_kib=max(r['rss_kib'] for r in rows)))


if __name__ == '__main__':
    with (ROOT/'E004'/'relations.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
