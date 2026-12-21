"""Replay E008 proposals with GT-free contact selection, train only."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
from .batch import available,selected
from .gap import aggregate
from .pilot import ROOT,digest,load,save
from .replay import paired
from .retain import decide
from .study_release import stop
from .surface import Measure
from .verify import read

SRC = ROOT/'E008/release1'
OUT = ROOT/'E009/retain1'


def one(job):
    i,paths,hashes,prior=job
    f=OUT/f'{i:04}.json'
    if f.exists():
        return len(json.loads(f.read_text())['trials'])==3
    if stop() or not available():
        return False
    assert [digest(p) for p in paths]==hashes
    mesh=Measure(load(paths,i),i)
    trials=[]
    for control,old in zip(prior['controls'],prior['trials'],strict=True):
        if stop():
            return False
        start=time.monotonic()
        base=control['baseline']
        new=old['result']
        action=old['info'].get('action','invalid')
        accepted=True
        log=dict(reason=action)
        if action=='release':
            accepted,log=decide(mesh,np.array(control['initial']['pose']),
                                np.array(base['pose']),np.array(new['pose']))
            if 'area_before' in log:
                assert abs(log['area_before']-base['stats']['contact_mm2'])<1e-6
                assert abs(log['area_after']-new['stats']['contact_mm2'])<1e-6
        trials.append(dict(level=old['level'],gate=log,info={},seconds=time.monotonic()-start,
                           result=new if accepted else base))
    save(f,dict(trials=trials))
    return True


def main():
    prior=read(SRC)
    assert len(prior)==100 and (SRC/'exit').read_text().strip()=='0'
    hashes=json.loads((SRC/'manifest.json').read_text())['inputs']
    cfg=dict(source=digest(SRC/'manifest.json'),workers=4,
             prior=[digest(SRC/f'{i:04}.json') for i in range(100)],
             code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    meta=OUT/'manifest.json'
    if meta.exists():
        assert json.loads(meta.read_text())==cfg
    else:
        save(meta,cfg)
    print(datetime.now(),os.getpid(),digest(meta),flush=True)
    jobs=[(i,p,hashes[i],prior[i]) for i,p in enumerate(selected(0,100))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,ok in enumerate(pool.map(one,jobs),1):
            if not ok:
                raise SystemExit(75 if stop() else 76)
            print(datetime.now(),i,'/100',flush=True)
    rows=[json.loads((OUT/f'{i:04}.json').read_text()) for i in range(100)]
    summary=aggregate([dict(trials=x['controls']) for x in prior],rows)
    for j,key in enumerate(('L0','L4','L6')):
        s=summary[key]
        s['retain']=s.pop('gap')
        s['decision_sec']=s.pop('timing')
        s['reasons']=dict(Counter(r['trials'][j]['gate']['reason'] for r in rows))
        a,b=[[r['trials'][j]['result'] for r in data] for data in (prior,rows)]
        s['vs_release']=paired(*[np.array([[r['rmse']] for r in group]) for group in (a,b)])
        s['more_lost']=sum(y['lost']>x['lost'] for x,y in zip(a,b))
        s['less_lost']=sum(y['lost']<x['lost'] for x,y in zip(a,b))
    save(OUT/'summary.json',summary)
    save(OUT/'done.json',dict(n=100,finished=str(datetime.now()),manifest=digest(meta)))


if __name__=='__main__':
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
