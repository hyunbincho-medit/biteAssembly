"""E038. Paired train replay of E022 skips. Save both frozen decisions per set."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
import numpy as np
from bitedata.refine import apply
from .study_moderate_t017 import (ROOT, OUT as PRIOR, STAGES, read, digest, save, report,
    require_resources, advance, finish, selected, PARAMS, table, frame, LEVELS, Measure,
    metrics, load, rms)
from .study_sparse_release_t017 import config as upstream
from .mutual_t017 import eligible, propose

OUT = ROOT/'E038/mutual1'
ARMS = ('mutual','one_way')


def config():
    require_resources()
    checked = upstream()
    cfg = read(PRIOR/'manifest.json')
    files = ('mutual_t017','study_mutual_t017','check_mutual_t017','test_mutual_t017',
             'normal_rank_t017','interleave_t017','support','motion_guard','anchor_t017',
             'band_tree_t017','tangent_t017','baseline','study_sparse_release_t017',
             'study_transfer_t017','study_moderate_t017','study_route_t017','study_tangent_t017',
             'study_recapture_t017','check_residual_t017','check_route_t017','check_replica_t017',
             'check_updates_t017','surface','relations','pilot','replay','study_release',
             'study_motion','moderate_t017','check_strata_t017','check_trials_t017','batch')
    code = {name:digest(Path(__file__).with_name(name+'.py')) for name in files}
    code['common'] = digest(Path('bitedata/refine.py'))
    return dict(inputs=cfg['inputs'],params=cfg['params'],split=cfg['split'],seed=802,
                code=code,checked=checked,workers=2,levels=list(LEVELS),bootstrap=17,
                arms=list(ARMS),order='alternate by set parity')


def process(job):
    require_resources()
    folder,i,pair,hashes,plane = job
    name = f'{i:04}.json'
    ref = read(PRIOR/folder.name/name)
    trials = {arm:[] for arm in ARMS}
    mesh = None
    for k,c,t in zip(LEVELS,ref['controls'],ref['trials'],strict=True):
        require_resources()
        assert c['level']==t['level']==k
        initial,old = c['initial'],t['result']
        active = t['anchor']==old and eligible(initial['stats'],old['stats'])
        predictions = {}
        if active:
            assert old==t['previous'] and t['info']['action'] in ('rejected','tie','ambiguous')
            if mesh is None:
                assert [digest(p) for p in pair]==hashes
                data = load(pair,i)
                mesh = Measure(data,i)
                _,(up,low),(_,ln),(u,v) = data
            a,b = np.array(initial['pose']),np.array(old['pose'])
            assert mesh.evaluate(a)[0]==initial['stats'] and mesh.evaluate(b)[0]==old['stats']
            for arm in (ARMS if i%2==0 else ARMS[::-1]):
                tick = time.monotonic()
                pose,info = propose(mesh,low,ln,a,b,require_resources,mutual=arm=='mutual')
                predictions[arm] = pose,info,time.monotonic()-tick
            require_resources()
            gt = np.linalg.solve(v,u)
            truth = apply(gt,up)
            gtmask = mesh.evaluate(gt)[1]
            for p,r in ((a,initial),(b,old)):
                assert abs(rms(apply(p,up),truth)-r['rmse'])<1e-8
        for arm in ARMS:
            result,info,seconds = old,dict(action='unchanged'),0.
            if active:
                pose,info,seconds = predictions[arm]
                if info['action']=='ranked':
                    result = metrics(mesh,pose,truth,gtmask,plane,v)
                else:
                    assert np.array_equal(pose,b)
            trials[arm].append(dict(level=k,info=info,seconds=seconds,result=result,
                                    anchor=t['anchor'],previous=old,retain=t['retain']))
    require_resources()
    assert not (folder/name).exists()
    save(folder/name,dict(controls=ref['controls'],**trials))


def arm_rows(rows,arm):
    return [dict(controls=r['controls'],trials=r[arm]) for r in rows]


def run():
    from .check_mutual_t017 import verify_stage
    cfg = config()
    m = OUT/'manifest.json'
    assert not m.exists()
    save(m,cfg)
    meta = digest(m)
    print(datetime.now(),os.getpid(),meta,flush=True)
    params = table(PARAMS)
    stages = {}
    for tag,lo,hi in STAGES:
        require_resources()
        assert cfg==config() and digest(m)==meta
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
        summaries = {arm:report(arm_rows(rows,arm)) for arm in ARMS}
        ref = read(PRIOR/tag/'summary.json')
        for arm in ARMS:
            for k,v in summaries[arm].items():
                assert v['vs_anchor']['before']==ref[k]['vs_initial']['after']
        s = summaries['mutual']
        ok = advance(s) and s['L6']['vs_anchor']['ge05']==0
        finish(d,meta,len(rows),summaries,ok)
        verify_stage(OUT,PRIOR,cfg,meta,tag,lo)
        stages[tag] = summaries
        print(datetime.now(),tag,ok,digest(d/'summary.json'),flush=True)
        if not ok:
            break
    finish(OUT,meta,hi-500,stages,ok)
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    require_resources()
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
