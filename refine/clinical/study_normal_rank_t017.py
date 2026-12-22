"""E036. Conditional train replication with a sealed E022 comparator."""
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
from .normal_rank_t017 import eligible, propose

OUT = ROOT/'E036/normal_rank1'


def config():
    require_resources()
    checked = upstream()
    cfg = read(PRIOR/'manifest.json')
    files = ('normal_rank_t017','study_normal_rank_t017','check_normal_rank_t017',
             'test_normal_rank_t017','interleave_t017','support','motion_guard','anchor_t017',
             'band_tree_t017','tangent_t017','baseline','study_sparse_release_t017',
             'study_transfer_t017','study_moderate_t017','study_route_t017','study_tangent_t017',
             'study_recapture_t017','check_residual_t017','check_route_t017','check_replica_t017',
             'check_updates_t017','surface','relations','pilot','replay','study_release')
    code = {name:digest(Path(__file__).with_name(name+'.py')) for name in files}
    code['common'] = digest(Path('bitedata/refine.py'))
    return dict(inputs=cfg['inputs'],params=cfg['params'],split=cfg['split'],seed=802,
                code=code,checked=checked,workers=2,levels=list(LEVELS),bootstrap=17)


def process(job):
    require_resources()
    folder,i,pair,hashes,plane = job
    name = f'{i:04}.json'
    ref = read(PRIOR/folder.name/name)
    trials = []
    mesh = None
    for k,c,t in zip(LEVELS,ref['controls'],ref['trials'],strict=True):
        require_resources()
        assert c['level']==t['level']==k
        initial,old = c['initial'],t['result']
        result,info = old,dict(action='unchanged')
        tick = time.monotonic()
        active = t['anchor']['pose']==old['pose'] and eligible(initial['stats'],old['stats'])
        seconds = time.monotonic()-tick
        if active:
            assert t['anchor']==old
            if mesh is None:
                assert [digest(p) for p in pair]==hashes
                data = load(pair,i)
                mesh = Measure(data,i)
                _,(up,low),(_,ln),(u,v) = data
            a,b = np.array(initial['pose']),np.array(old['pose'])
            assert mesh.evaluate(a)[0]==initial['stats'] and mesh.evaluate(b)[0]==old['stats']
            tick = time.monotonic()
            pose,info = propose(mesh,low,ln,a,b,require_resources)
            seconds += time.monotonic()-tick
            require_resources()
            # Evaluation-only values are constructed after the proposal is fixed.
            gt = np.linalg.solve(v,u)
            truth = apply(gt,up)
            for p,r in ((a,initial),(b,old)):
                assert abs(rms(apply(p,up),truth)-r['rmse'])<1e-8
            if info['action']=='ranked':
                result = metrics(mesh,pose,truth,mesh.evaluate(gt)[1],plane,v)
            else:
                assert np.array_equal(pose,b)
        trials.append(dict(level=k,info=info,seconds=seconds,result=result,anchor=t['anchor'],
                           previous=old,retain=t['retain']))
    assert not (folder/name).exists()
    save(folder/name,dict(controls=ref['controls'],trials=trials))


def run():
    from .check_normal_rank_t017 import verify_stage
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
        s = report(rows)
        ref = read(PRIOR/tag/'summary.json')
        for k,v in s.items():
            assert v['vs_anchor']['before']==ref[k]['vs_initial']['after']
        assert all(t['result']['stats']['suspected_mm2']<=t['previous']['stats']['suspected_mm2']
                   for r in rows for t in r['trials'])
        ok = advance(s) and s['L6']['vs_anchor']['ge1']==0
        finish(d,meta,len(rows),s,ok)
        verify_stage(OUT,PRIOR,cfg,meta,tag,lo)
        stages[tag] = s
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
