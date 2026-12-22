"""E021. Locked train remainder. Reuse E020 and compute only the missing strong branch."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
from bitedata.refine import apply
from .study_route_t017 import (combine,report,finish,advance,read,digest,save,require_resources,
                               BOUND,BM,ROOT,OUT as ROUTE,sealed)
from .study_moderate_t017 import config as verify_route
from .study_bounded_t017 import freeze as verify_bound
from .study_recapture_t017 import advance as passed
from .study_motion import completed
from .pilot import load,table,rms
from .batch import selected
from .relations import LEVELS,Measure,frame,metrics,PARAMS
from .tangent_t017 import eligible
from .strong_t017 import propose
from .quality_t017 import audit_legacy,points,summarize
from .quality_retry_t017 import parameters
from .check_replica_t017 import compare

OUT = ROOT/'E021/remainder1'
SOURCE = BOUND/'holdout'


def validate():
    require_resources()
    cfg = verify_bound()
    verify_route()
    assert digest(BOUND/'manifest.json')==BM
    assert read(BOUND/'manifest.json')==cfg
    assert len(set(map(tuple,cfg['inputs'])))==2911
    assert cfg['inputs'][:2400]==read(ROUTE/'manifest.json')['inputs']
    q = ROOT/'E014/quality3'
    completed(q,1200)
    assert digest(q/'summary.json')=='d77d0da1e5d35f2a899c3a3a2da13372a7a24e07f44bbc36829a19853f7ccfa9'
    assert digest(Path(__file__).with_name('quality_t017.py'))=='bc749e94e1fac020581768da93c0f252ef3a3da63ef88cf90e7a1f1a1b9216c9'
    assert digest(Path(__file__).with_name('quality_retry_t017.py'))=='0fc84a58a3caa8d6dda0fa634597eac63ec33fb1f1b7eb7ba82c42f7d61ae28c'
    return cfg


def gates():
    cfg = validate()
    assert completed(BOUND,2911)==cfg
    sealed(BOUND,2911,BM)
    sealed(SOURCE,511,BM)
    s = read(SOURCE/'summary.json')
    assert s==read(BOUND/'summary.json')['holdout']
    ok = passed(s)
    assert read(BOUND/'done.json')['passed']==read(SOURCE/'done.json')['passed']==ok
    return ok


def config():
    if not gates():
        raise SystemExit(77)
    cfg = read(BOUND/'manifest.json')
    code = {k:digest(Path(__file__).with_name(k)) for k in (
        'route_holdout_t017.py','study_route_t017.py','route_t017.py','strong_t017.py',
        'tangent_t017.py','quality_t017.py','quality_retry_t017.py','study_moderate_t017.py',
        'check_replica_t017.py','study_bounded_t017.py','baseline.py','support.py','relations.py')}
    return dict(inputs=cfg['inputs'][2400:],split=cfg['split'],params=cfg['params'],bounded=BM,
                route=digest(ROUTE/'manifest.json'),source=digest(SOURCE/'summary.json'),
                seed=802,quality_seed=0,threshold=.5,code=code,workers=3)


def process(job):
    i,pair,hashes,plane = job
    name = f'{i:04}.json'
    require_resources()
    assert [digest(p) for p in pair]==hashes
    ref = read(SOURCE/'raw/anchor'/name)
    bound = read(SOURCE/name)
    assert ref['controls']==bound['controls']
    mesh = None
    trials = []
    for k,c,t in zip(LEVELS,ref['controls'],ref['trials'],strict=True):
        require_resources()
        assert c['level']==t['level']==k
        a,b = c['initial'],t['result']
        start = time.monotonic()
        active = eligible(a['stats'],b['stats'])
        seconds = time.monotonic()-start
        result,info = b,dict(action='unchanged')
        if active:
            if mesh is None:
                data = load(pair,i)
                mesh = Measure(data,i)
                _,(up,low),(_,ln),(u,v) = data
                gt = np.linalg.inv(v)@u
                truth = apply(gt,up)
                _,mask,_ = mesh.evaluate(gt)
            initial,previous = np.array(a['pose']),np.array(b['pose'])
            for pose,r in ((initial,a),(previous,b)):
                assert mesh.evaluate(pose)[0]==r['stats']
                assert abs(rms(apply(pose,up),truth)-r['rmse'])<1e-8
            start = time.monotonic()
            pred,info = propose(mesh,low,ln,initial,previous)
            seconds += time.monotonic()-start
            require_resources()
            if info['action']=='tangent':
                result = metrics(mesh,pred,truth,mask,plane,v)
                assert result['stats']['contact_mm2']>=100
            else:
                assert np.array_equal(previous,pred)
        trials.append(dict(level=k,info=info,seconds=seconds,result=result,previous=b,retain=t['retain']))
    strong = dict(controls=ref['controls'],trials=trials)
    save(OUT/'strong'/name,strong)
    save(OUT/'holdout'/name,combine(ref,strong,bound))


def quality(i,pair,hashes,params):
    require_resources()
    assert [digest(p) for p in pair]==hashes
    key = pair[0].parent.name
    up,low = points(key,params[key])
    gap = float(cKDTree(low.astype(float)).query(up.astype(float))[0].min())
    assert np.isfinite(gap) and gap>=0
    name = f'{i:04}.json'
    a,b,c = [read(d/name) for d in (OUT/'holdout',SOURCE,OUT/'strong')]
    assert a['controls']==b['controls']==c['controls']
    trials = {}
    for k,x,t,v,w in zip(LEVELS,a['controls'],a['trials'],b['trials'],c['trials'],strict=True):
        assert t['previous']==v['previous']==w['previous']
        methods = dict(initial=x['initial'],baseline=x['baseline'],e014=t['previous'],
                       e019=w['result'],e020=v['result'],e021=t['result'])
        trials[f'L{k}'] = {k:[round(r['rmse'],10),r['lost']] for k,r in methods.items()}
    save(OUT/'quality'/name,dict(gap=gap,floating=gap>.5,trials=trials))


def progress(stage,n):
    require_resources()
    total = n if stage=='holdout' else 511+n
    save(OUT/'progress.json',dict(stage=stage,within=n,completed=total,n=1022))
    if n==1 or n%10==0 or n==511:
        print(datetime.now(),stage,n,flush=True)


def run():
    cfg = config()
    m = OUT/'manifest.json'
    assert not m.exists()
    save(m,cfg)
    meta = digest(m)
    print(datetime.now(),os.getpid(),meta,flush=True)
    pairs = selected(2900,3411)
    assert len(pairs)==511
    for k in ('holdout','strong'):
        (OUT/k).mkdir()
    params = table(PARAMS)
    jobs = [(i,p,h,frame(params[p[0].parent.name])) for i,p,h in
            zip(range(2900,3411),pairs,cfg['inputs'],strict=True)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for n,_ in enumerate(pool.map(process,jobs),1):
            progress('holdout',n)
    rows = [read(OUT/'holdout'/f'{i:04}.json') for i in range(2900,3411)]
    s = report(rows)
    compare(rows,s)
    for k,v in s.items():
        assert v['vs_anchor']['before']==read(SOURCE/'summary.json')[k]['vs_anchor']['before']
    ok = advance(s)
    finish(OUT/'holdout',meta,511,s,ok)
    print(datetime.now(),'holdout',ok,sealed(OUT/'holdout',511,meta),flush=True)
    # D-027 is evaluation only, also report a rejected prediction block.
    assert config()==cfg and digest(m)==meta
    q = OUT/'quality'
    q.mkdir()
    params = parameters(PARAMS)
    audit_legacy(params)
    for n,(i,p,h,_) in enumerate(jobs,1):
        quality(i,p,h,params)
        progress('quality',n)
    data = [read(q/f'{i:04}.json') for i in range(2900,3411)]
    groups = dict(all=summarize(data))
    for label,flag in (('gt05',True),('le05',False)):
        part = [r for r in data if r['floating']==flag]
        groups[label] = summarize(part) if part else dict(n=0)
    for k,v in s.items():
        assert abs(groups['all']['levels'][k]['e021']['mean']-v['vs_anchor']['after']['mean'])<1e-9
    finish(q,meta,511,groups,True)
    finish(OUT,meta,511,dict(holdout=s,quality=groups),ok)
    print(datetime.now(),'complete',ok,flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
