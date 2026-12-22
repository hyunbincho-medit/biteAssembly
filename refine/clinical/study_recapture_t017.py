"""E015. Screen and repeat on fixed E014 outputs, then untouched train cases."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
import numpy as np
from bitedata.refine import apply
from .batch import selected
from .pilot import ROOT,digest,save,table,load,rms
from .relations import PARAMS,LEVELS,Measure,frame,metrics
from .study_motion import require_resources,read,completed
from .study_anchor_t017 import OUT as PRIOR, process as anchor, report, verify
from .recapture_t017 import WIDE, sparse, propose
from .replay import paired

OUT = ROOT/'E015/recapture1'
STAGES = [('screen',500,1700),('repeat',1700,2900),('holdout',2900,3411)]
SOURCE = '06a98cc304ada6496585839543b55b4760f53b4b33f821bc18b2f7ee532d6d0a'


def process(job):
    directory,i,paths,hashes,plane = job
    require_resources()
    name = f'{i:04}.json'
    if i<1700:
        source = PRIOR/'screen'
    elif i<2900:
        source = PRIOR/f'fresh{1+(i-1700)//400}'
    else:
        source = directory/'anchor'
        anchor((source,i,paths,hashes,plane))
    prior = read(source/name)
    mesh = None
    trials = []
    for level,c,t in zip(LEVELS,prior['controls'],prior['trials'],strict=True):
        require_resources()
        assert c['level']==t['level']==level
        prev = t['result']
        init = c['initial']
        start = time.monotonic()
        active = sparse(init['stats']) and sparse(prev['stats'])
        seconds = time.monotonic()-start
        result = prev
        info = dict(action='unchanged')
        if active:
            if mesh is None:
                assert [digest(p) for p in paths]==hashes
                data = load(paths,i)
                mesh = Measure(data,i)
                _,(up,low),(_,ln),(u,l) = data
                gt = np.linalg.inv(l)@u
                truth = apply(gt,up)
                _,mask,_ = mesh.evaluate(gt)
            initial,pred = np.array(init['pose']),np.array(prev['pose'])
            for p,x in ((initial,init),(pred,prev)):
                assert mesh.evaluate(p)[0]==x['stats']
                assert abs(rms(apply(p,up),truth)-x['rmse'])<1e-8
            start = time.monotonic()
            pose,info = propose(mesh,low,ln,initial,pred)
            seconds += time.monotonic()-start
            if info['action']=='recapture':
                result = metrics(mesh,pose,truth,mask,plane,l)
            else:
                assert np.array_equal(pose,pred)
        trials.append(dict(level=level,seconds=seconds,result=result,info=info,
                           retain=t['retain'],previous=prev))
    save(directory/name,dict(controls=prior['controls'],trials=trials))


def summarize(rows):
    summary = report(rows)
    for j,level in enumerate(LEVELS):
        group = [r['trials'][j] for r in rows]
        s = summary[f'L{level}']
        s['recapture'] = s.pop('anchor')
        score = paired(*[np.array([[t[k]['rmse']] for t in group]) for k in ('previous','result')])
        lost = [t['result']['lost']-t['previous']['lost'] for t in group]
        score.update(loss_up=sum(v>0 for v in lost),loss_down=sum(v<0 for v in lost))
        s['vs_anchor'] = score
    return summary


def advance(summary):
    a,b,c = (summary[k]['vs_anchor'] for k in ('L0','L4','L6'))
    return (all(s['new5']==0 for s in (a,b,c)) and c['rescued5']>0
            and c['after']['mean']<c['before']['mean']
            and all(s['ge1']==0 and s['after']['mean']<=s['before']['mean']+.001 for s in (a,b)))


def check_source():
    require_resources()
    cfg = completed(PRIOR,1200)
    assert digest(PRIOR/'manifest.json')==SOURCE and read(PRIOR/'done.json')['decision']=='completed'
    assert digest(PRIOR/'summary.json')==read(PRIOR/'done.json')['summary']
    verify()
    for k,v in cfg['code'].items():
        assert digest(Path(__file__).with_name(k))==v
    checks = {}
    for tag in ('screen','fresh1','fresh2','fresh3'):
        folder = PRIOR/tag
        done = read(folder/'done.json')
        assert done['manifest']==SOURCE and done['summary']==digest(folder/'summary.json')
        assert done['n']==(1200 if tag=='screen' else 400)
        checks[tag]=done['summary']
    assert checks['screen']=='28f84dcfd39c7b67a459e460b4c92881ea10e34a04418ba42663f9a5a2cd78b9'
    return cfg,checks


def run():
    cfg,checks = check_source()
    hashes = read(ROOT/'E003/remaining/manifest.json')['inputs']
    assert len(set(map(tuple,hashes)))==len(hashes)==2911 and cfg['inputs']==hashes[:2400]
    params = table(PARAMS)
    meta = OUT/'manifest.json'
    assert not meta.exists()
    code = {k:digest(Path(__file__).with_name(k)) for k in
            ('recapture_t017.py','study_recapture_t017.py','study_anchor_t017.py')}
    save(meta,dict(code=code,source=SOURCE,checks=checks,inputs=hashes,split=cfg['split'],
                   params=cfg['params'],workers=4,seed=802,wide=WIDE,stages=STAGES))
    fixed = digest(meta)
    print(datetime.now(),os.getpid(),fixed,flush=True)
    summaries = {}
    for tag,start,end in STAGES:
        require_resources()
        assert digest(meta)==fixed and check_source()[1]==checks
        d = OUT/tag
        d.mkdir()
        if tag=='holdout':
            (d/'anchor/raw/reference').mkdir(parents=True)
        jobs = [(d,i,p,hashes[i-500],frame(params[p[0].parent.name]))
                for i,p in zip(range(start,end),selected(start,end),strict=True)]
        print(datetime.now(),tag,'start',flush=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            for n,_ in enumerate(pool.map(process,jobs),1):
                save(OUT/'progress.json',dict(stage=tag,completed=start-500+n,n=2911,within=n))
                if n==1 or n%10==0:
                    print(datetime.now(),tag,n,flush=True)
        rows = [read(d/f'{i:04}.json') for i in range(start,end)]
        s = summarize(rows)
        if tag!='holdout':
            ref = read((PRIOR/'screen' if tag=='screen' else PRIOR)/'summary.json')
            for k,v in s.items():
                assert v['vs_anchor']['before']==ref[k]['vs_initial']['after']
        require_resources()
        ok = advance(s)
        save(d/'summary.json',s)
        save(d/'done.json',dict(manifest=fixed,summary=digest(d/'summary.json'),n=len(rows),passed=ok))
        assert read(d/'done.json')['summary']==digest(d/'summary.json')
        summaries[tag] = s
        print(datetime.now(),tag,ok,digest(d/'summary.json'),flush=True)
        if not ok:
            break
    require_resources()
    save(OUT/'summary.json',summaries)
    save(OUT/'done.json',dict(n=end-500,manifest=fixed,summary=digest(OUT/'summary.json'),
                               last=tag,passed=ok))
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
