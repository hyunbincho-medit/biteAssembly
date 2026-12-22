"""E025. Standalone train trial against the frozen E021 outputs."""
from datetime import datetime
from pathlib import Path
import fcntl
import os
import time
import numpy as np
from bitedata.refine import apply
from .study_moderate_t017 import (ROOT,PRIOR,STAGES,read,digest,save,require_resources,
    report,finish,config as upstream,selected,PARAMS,table,frame,LEVELS,Measure,metrics,load,rms)
from .shield_t017 import eligible,propose
from .check_replica_t017 import compare

OUT = ROOT/'E025/shield1'


def config():
    cfg = upstream()
    code = {k:digest(Path(__file__).with_name(k)) for k in
            ('rollback_t017.py','shield_t017.py','study_shield_t017.py','study_moderate_t017.py',
             'check_replica_t017.py','anchor_t017.py','motion_guard.py','relations.py')}
    return dict(inputs=cfg['inputs'],split=cfg['split'],params=cfg['params'],seed=802,code=code,
                source=cfg['route'],target=-.49,max_step=.25,overlap=1.,workers=1)


def process(d,i,pair,hashes,plane):
    require_resources()
    path = f'{i:04}.json'
    row = read(PRIOR/d.name/path)
    trials = []
    mesh = None
    for k,c,t in zip(LEVELS,row['controls'],row['trials'],strict=True):
        assert k==c['level']==t['level']
        a,b = c['initial'],t['result']
        start = time.monotonic()
        active = eligible(a['stats'],b['stats'])
        seconds = time.monotonic()-start
        y,info = b,dict(action='unchanged')
        if active:
            require_resources()
            if mesh is None:
                assert [digest(p) for p in pair]==hashes
                data = load(pair,i)
                mesh = Measure(data,i)
                u,v = data[-1]
                gt = np.linalg.inv(v)@u
                truth = apply(gt,mesh.up)
                _,mask,_ = mesh.evaluate(gt)
            initial,end = np.array(a['pose']),np.array(b['pose'])
            for p,x in ((initial,a),(end,b)):
                assert mesh.evaluate(p)[0]==x['stats']
                assert abs(rms(apply(p,mesh.up),truth)-x['rmse'])<1e-8
            start = time.monotonic()
            pose,info = propose(mesh,initial,end,require_resources)
            seconds += time.monotonic()-start
            if info['action']=='shield':
                y = metrics(mesh,pose,truth,mask,plane,v)
                assert y['lost']<=b['lost']
                assert y['stats']['depth_mm']==0 and y['stats']['suspected_mm2']==0
            else:
                assert np.array_equal(pose,end)
        trials.append(dict(level=k,info=info,seconds=seconds,result=y,anchor=t['previous'],
                           previous=b,retain=t['retain']))
    save(d/path,dict(controls=row['controls'],trials=trials))
    return read(d/path)


def passes(scores):
    a,b,c = [scores[k]['vs_anchor'] for k in ('L0','L4','L6')]
    return (sum(s['actions'].get('shield',0) for s in scores.values())>0 and
            all(x['new5']==0 and x['ge05']==0 and x['loss_up']==0 for x in (a,b,c))
            and all(x['after']['mean']<=x['before']['mean']+.001 for x in (a,b,c)))


def run():
    cfg = config()
    m = OUT/'manifest.json'
    assert not m.exists()
    save(m,cfg)
    meta = digest(m)
    print(datetime.now(),os.getpid(),meta,flush=True)
    params = table(PARAMS)
    results = {}
    for tag,lo,hi in STAGES:
        assert config()==cfg and digest(m)==meta
        d = OUT/tag
        d.mkdir()
        rows = []
        for i,p in zip(range(lo,hi),selected(lo,hi),strict=True):
            rows.append(process(d,i,p,cfg['inputs'][i-500],frame(params[p[0].parent.name])))
            save(OUT/'progress.json',dict(stage=tag,within=len(rows),completed=i-499,n=2400))
            if len(rows)==1 or len(rows)%50==0:
                print(datetime.now(),tag,len(rows),flush=True)
        s = report(rows)
        compare(rows,s)
        ref = read(PRIOR/tag/'summary.json')
        for k,v in s.items():
            assert v['vs_anchor']['before']==ref[k]['vs_initial']['after']
        results[tag] = s
        ok = passes(s)
        finish(d,meta,len(rows),s,ok)
        print(datetime.now(),tag,ok,digest(d/'summary.json'),flush=True)
        if not ok:
            break
    finish(OUT,meta,hi-500,results,ok)
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
