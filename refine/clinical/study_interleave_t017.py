"""E035. Evaluate interleaved tangent starts against sealed E022 results."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
import numpy as np
from bitedata.refine import apply
from .study_moderate_t017 import (ROOT,OUT as PRIOR,STAGES,read,digest,save,report,
    require_resources,advance,finish,selected,PARAMS,table,frame,LEVELS,Measure,metrics,load,rms)
from .study_sparse_release_t017 import config as upstream
from .interleave_t017 import eligible,propose

OUT = ROOT/'E035/interleave1'


def config():
    checked = upstream()
    cfg = read(PRIOR/'manifest.json')
    code = {k:digest(Path(__file__).with_name(k+'.py')) for k in
            ('study_interleave_t017','interleave_t017','study_sparse_release_t017','study_transfer_t017',
             'study_moderate_t017','fast_live_t017','band_tree_t017','tangent_t017','study_tangent_t017',
             'check_interleave_t017','check_residual_t017','test_interleave_t017',
             'anchor_t017','motion_guard','support','study_route_t017','study_recapture_t017','replay','surface','relations')}
    return dict(inputs=cfg['inputs'],params=cfg['params'],split=cfg['split'],seed=802,
                workers=2,code=code,checked=checked)


def process(job):
    d,i,pair,hashes,plane = job
    name = f'{i:04}.json'
    require_resources()
    row = read(PRIOR/d.name/name)
    mesh = None
    trials = []
    for k,c,t in zip(LEVELS,row['controls'],row['trials'],strict=True):
        require_resources()
        assert c['level']==t['level']==k
        a,b = c['initial'],t['result']
        old = t['result']
        start = time.monotonic()
        active = (t['anchor']['pose']==b['pose'] and eligible(a['stats'],b['stats']))
        seconds = time.monotonic()-start
        result,info = old,dict(action='unchanged')
        if active:
            assert t['anchor']==b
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
            start = time.monotonic()
            pred,info = propose(mesh,low,ln,initial,previous,require_resources)
            seconds += time.monotonic()-start
            require_resources()
            if info['action']=='interleave':
                result = metrics(mesh,pred,truth,mask,plane,v)
            else:
                assert np.array_equal(previous,pred)
        trials.append(dict(level=k,info=info,seconds=seconds,result=result,anchor=t['anchor'],
                           previous=old,retain=t['retain']))
    save(d/name,dict(controls=row['controls'],trials=trials))


def run():
    cfg = config()
    m = OUT/'manifest.json'
    assert not m.exists()
    save(m,cfg)
    meta = digest(m)
    print(datetime.now(),os.getpid(),meta,flush=True)
    params = table(PARAMS)
    scores = {}
    for tag,lo,hi in STAGES:
        assert config()==cfg and digest(m)==meta
        d = OUT/tag
        d.mkdir()
        jobs = [(d,i,p,cfg['inputs'][i-500],frame(params[p[0].parent.name]))
                for i,p in zip(range(lo,hi),selected(lo,hi),strict=True)]
        with ProcessPoolExecutor(max_workers=2) as pool:
            for n,_ in enumerate(pool.map(process,jobs),1):
                require_resources()
                save(OUT/'progress.json',dict(stage=tag,within=n,n=2400,completed=lo-500+n))
                if n==1 or n%25==0:
                    print(datetime.now(),tag,n,flush=True)
        rows = [read(d/f'{i:04}.json') for i in range(lo,hi)]
        s = report(rows)
        ref = read(PRIOR/tag/'summary.json')
        for k,v in s.items():
            assert v['vs_anchor']['before']==ref[k]['vs_initial']['after']
        # The paired reference named vs_anchor in this shared schema is E022.
        ok = advance(s) and all(t['result']['stats']['suspected_mm2']<=t['previous']['stats']['suspected_mm2']
                                for r in rows for t in r['trials'])
        finish(d,meta,len(rows),s,ok)
        from .check_interleave_t017 import verify_stage
        verify_stage(OUT, PRIOR, cfg, meta, tag, lo)
        scores[tag] = s
        print(datetime.now(),tag,ok,digest(d/'summary.json'),flush=True)
        if not ok:
            break
    finish(OUT,meta,hi-500,scores,ok)
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    require_resources()
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
