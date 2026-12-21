"""Compare T-007 and a fixed 0.2 mm gap using guard3's archived starts."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
from bitedata import refine as rf
from .baseline import W07, rigid
from .batch import selected, available
from .pilot import ROOT, digest, load, rms, save, table
from .relations import PARAMS, SRC, LEVELS, frame, metrics, med, Measure
from .replay import paired
from .verify import read

CONTROL = ROOT/'E004/guard3'
OUT = ROOT/'E004/gap02'
SETTING = dict(W07,gap=.2)


def candidate(up,low,ln,initial):
    assert rigid(initial)
    y, info = rf.refine(up,low,ln/np.linalg.norm(ln,axis=1,keepdims=True),initial,**SETTING)
    if not rigid(y):
        return initial,dict(reason='invalid')
    return y, info


def evaluate(job):
    i,paths,hashes,plane,prior = job
    target = OUT/f'{i:04}.json'
    if target.exists():
        return len(json.loads(target.read_text())['trials'])==len(LEVELS)
    if not available() or (ROOT/'STOP').exists():
        return False
    assert [digest(p) for p in paths]==hashes
    data = load(paths,i)
    _,(up,low),(_,ln),(u,l) = data
    mesh = Measure(data,i)
    gt = np.linalg.inv(l)@u
    truth = rf.apply(gt,up)
    stats,mask,_ = mesh.evaluate(gt)
    assert prior['gt']==stats
    trials = []
    for level,x in zip(LEVELS,prior['trials'],strict=True):
        if not available() or (ROOT/'STOP').exists():
            return False
        assert level==x['level']
        for k in ('initial','baseline'):
            assert abs(rms(rf.apply(np.array(x[k]['pose']),up),truth)-x[k]['rmse']) < 1e-9
        initial = np.array(x['initial']['pose'])
        t = time.monotonic()
        pose,info = candidate(up,low,ln,initial)
        elapsed = time.monotonic()-t
        result = metrics(mesh,pose,truth,mask,plane,l)
        trials.append(dict(level=level,seconds=elapsed,info=info,result=result))
    save(target,dict(trials=trials,rss_kib=resource.getrusage(0).ru_maxrss))
    return True


def aggregate(prior, rows):
    summary = {}
    for j,level in enumerate(LEVELS):
        a,b = [[r['trials'][j][k] for r in prior] for k in ('initial','baseline')]
        c = [r['trials'][j]['result'] for r in rows]
        x,y,z = [np.array([[r['rmse']] for r in group]) for group in (a,b,c)]
        out = dict(vs_initial=paired(x,z),vs_baseline=paired(y,z),
                   timing=med([r['trials'][j]['seconds'] for r in rows]),
                   fallback=sum('reason' in r['trials'][j]['info'] for r in rows))
        for name,group in [('baseline',b),('gap',c)]:
            block = {k:med([r[k] for r in group]) for k in ('precision','recall','directional_rms')}
            block.update({k:med([r['stats'][k] for r in group])
                          for k in ('contact_mm2','suspected_mm2','unknown')})
            block['pen_increase'] = sum(r['stats']['suspected_mm2']>p['stats']['suspected_mm2']
                                        for r,p in zip(group,a))
            block['loss_increase'] = sum(r['lost']>p['lost'] for r,p in zip(group,a))
            out[name] = block
        summary[f'L{level}'] = out
    return summary


def main():
    prior = read(CONTROL)
    assert len(prior)==100
    ref = json.loads((CONTROL/'manifest.json').read_text())
    assert digest(PARAMS)==ref['plane'] and digest(SRC/'manifest.json')==ref['source']
    files = selected(0,100)
    hashes = json.loads((SRC/'manifest.json').read_text())['inputs']
    params = table(PARAMS)
    cfg = dict(control=digest(CONTROL/'manifest.json'), setting=SETTING,
               inputs=[digest(CONTROL/f'{i:04}.json') for i in range(100)],
               code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}, workers=4)
    manifest = OUT/'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==cfg
    else:
        save(manifest,cfg)
    print(datetime.now(),os.getpid(),digest(manifest),flush=True)
    jobs = [(i,p,hashes[i],frame(params[p[0].parent.name]),prior[i]) for i,p in enumerate(files)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,ok in enumerate(pool.map(evaluate,jobs),1):
            if not ok:
                raise SystemExit(75 if (ROOT/'STOP').exists() else 76)
            print(datetime.now(),i,'/100',flush=True)
    rows = [json.loads((OUT/f'{i:04}.json').read_text()) for i in range(100)]
    save(OUT/'summary.json',aggregate(prior,rows))
    save(OUT/'done.json',dict(n=100,finished=str(datetime.now()),manifest=digest(manifest),
                               max_worker_rss_kib=max(r['rss_kib'] for r in rows)))


if __name__=='__main__':
    with (ROOT/'E004'/'relations.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
