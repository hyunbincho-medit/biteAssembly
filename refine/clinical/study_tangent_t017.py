"""E018: frozen E014 train screen, 400 pilot and conditional 800 replication."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
import numpy as np
from bitedata.refine import apply
from .pilot import ROOT,save,digest,load,rms,table
from .batch import selected
from .study_motion import read,require_resources
from .study_relax_t017 import freeze,PRIOR,summarize
from .relations import PARAMS,LEVELS,frame,Measure,metrics
from .tangent_t017 import eligible,propose,COUNT,SHIFT

OUT = ROOT/'E018/tangent1'
STAGES = [('pilot',500,900),('repeat',900,1700)]


def config():
    cfg = freeze('screen1')
    src = Path(__file__).parent
    files = {k:digest(src/k) for k in ('tangent_t017.py','study_tangent_t017.py','support.py',
                                      'baseline.py','motion_guard.py','anchor_t017.py')}
    files['bitedata/refine.py'] = digest(Path('bitedata/refine.py'))
    return dict(source=cfg['source'],upstream=cfg['code'],ref=cfg['ref'],code=files,
                inputs=cfg['inputs'],split=cfg['split'],params=cfg['params'],seed=802,
                workers=3,count=COUNT,shift=SHIFT,stages=STAGES)


def process(job):
    out,i,pair,hashes,plane = job
    name = f'{i:04}.json'
    require_resources()
    row = read(PRIOR/'screen'/name)
    mesh = None
    trials = []
    for l,c,t in zip(LEVELS,row['controls'],row['trials'],strict=True):
        require_resources()
        assert l==t['level']==c['level']
        a,b = c['initial'],t['result']
        start = time.monotonic()
        active = eligible(a['stats'],b['stats'])
        seconds = time.monotonic()-start
        result,info = b,dict(action='unchanged')
        if active:
            if mesh is None:
                assert [digest(p) for p in pair]==hashes
                data = load(pair,i)
                mesh = Measure(data,i)
                _,(up,low),(_,ln),(u,v) = data
                gt = np.linalg.inv(v)@u
                truth = apply(gt,up)
                _,mask,_ = mesh.evaluate(gt)
            initial,previous = np.array(a['pose']),np.array(b['pose'])
            for pose,ref in ((initial,a),(previous,b)):
                assert mesh.evaluate(pose)[0]==ref['stats']
                assert abs(rms(apply(pose,up),truth)-ref['rmse'])<1e-8
            require_resources()
            start = time.monotonic()
            pred,info = propose(mesh,low,ln,initial,previous)
            seconds += time.monotonic()-start
            require_resources()
            if info['action']=='tangent':
                result = metrics(mesh,pred,truth,mask,plane,v)
            else:
                assert np.array_equal(previous,pred)
        trials.append(dict(level=l,info=info,seconds=seconds,result=result,previous=b,retain=t['retain']))
    save(out/name,dict(controls=row['controls'],trials=trials))


def advance(s):
    a,b,c = (s[k]['vs_anchor'] for k in ('L0','L4','L6'))
    return (all(x['new5']==0 for x in (a,b,c))
            and all(x['ge05']==0 and x['after']['mean']<=x['before']['mean']+.001 for x in (a,b))
            and c['rescued5']>=1 and c['after']['mean']<c['before']['mean']
            and c['loss_up']<=c['loss_down'])


def finish(path,meta,n,s,ok):
    require_resources()
    save(path/'summary.json',s)
    save(path/'done.json',dict(manifest=meta,summary=digest(path/'summary.json'),n=n,passed=ok))


def run():
    cfg = config()
    path = OUT/'manifest.json'
    assert not path.exists()
    save(path,cfg)
    meta = digest(path)
    print(datetime.now(),os.getpid(),meta,flush=True)
    params = table(PARAMS)
    all_scores = {}
    for tag,lo,hi in STAGES:
        assert cfg==config() and digest(path)==meta
        d = OUT/tag
        d.mkdir()
        jobs = [(d,i,p,cfg['inputs'][i-500],frame(params[p[0].parent.name]))
                for i,p in zip(range(lo,hi),selected(lo,hi),strict=True)]
        print(datetime.now(),tag,'start',flush=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            for n,_ in enumerate(pool.map(process,jobs),1):
                save(OUT/'progress.json',dict(stage=tag,within=n,completed=lo-500+n,n=1200))
                if n==1 or n%10==0:
                    print(datetime.now(),tag,n,flush=True)
        rows = [read(d/f'{i:04}.json') for i in range(lo,hi)]
        s = summarize(rows)
        for v in s.values():
            v['tangent'] = v.pop('recapture')
        ok = advance(s)
        finish(d,meta,len(rows),s,ok)
        all_scores[tag] = s
        print(datetime.now(),tag,ok,digest(d/'summary.json'),flush=True)
        if not ok:
            break
    finish(OUT,meta,hi-500,all_scores,ok)
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
