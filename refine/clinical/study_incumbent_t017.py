"""E034. Exact cross-group bounds vs E029 with a gated replication."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import fcntl
import os
import time
import numpy as np
from .study_center_t017 import (ROOT, SOURCE, require_resources, read, digest, load, selected,
    Measure, finish, completed, sealed, save, summarize, OUT as PRIOR, config as upstream)
from .check_cache_t017 import audit
from .center_surface_t017 import refine_pose as original
from .incumbent_t017 import refine_pose as optimized

OUT = ROOT/'E034/incumbent1'
META = '757531404651b6703d596936d7175468ca2513ea5bdcecdb5728833b0a6d3265'


def config():
    require_resources()
    cfg = upstream()
    assert digest(PRIOR/'manifest.json')==META and completed(PRIOR,200)==cfg
    assert read(PRIOR/'done.json')['passed']
    h = sealed(PRIOR,200,META)
    assert read(PRIOR/'progress.json')==dict(stage='repeat',within=160,completed=200,n=200)
    for tag,n in (('pilot',40),('repeat',160)):
        sealed(PRIOR/tag,n,META)
        assert read(PRIOR/tag/'done.json')['passed']
        assert read(PRIOR/tag/'summary.json')==read(PRIOR/'summary.json')[tag]
    code = {k:digest(Path(__file__).with_name(k)) for k in
            ('incumbent_t017.py','study_incumbent_t017.py','test_incumbent_t017.py')}
    return dict(cfg,center_meta=META,center_summary=h,incumbent=code)


def process(job):
    d,i,pair,hashes = job
    require_resources()
    assert [digest(p) for p in pair]==hashes
    data = load(pair,i)
    low,ln = data[1][1],data[2][1]
    start = time.perf_counter()
    mesh = Measure(data,i)
    build = time.perf_counter()-start
    name = f'{i:04}.json'
    reference = read(SOURCE/'repeat'/name)
    trials = {}
    for j in (1,2):
        c,t = reference['controls'][j],reference['trials'][j]
        assert c['level']==t['level']==(4 if j==1 else 6)
        initial = np.array(c['initial']['pose'])
        results = {}
        order = [('original',original),('optimized',optimized)]
        reverse = bool((i+j)%2)
        for label,fn in order[::-1] if reverse else order:
            require_resources()
            start = time.perf_counter()
            a,b,info = fn(mesh,low,ln,initial.copy(),require_resources)
            results[label] = (time.perf_counter()-start,a,b,info)
        u,x,y,p = results['original']
        v,z,w,q = results['optimized']
        same = (0<=q['pairs']<=p['pairs'] and np.array_equal(x,z) and np.array_equal(y,w) and
                all(p[k]==q[k] for k in ('route','action','hits','misses')))
        archived = np.array_equal(x,t['anchor']['pose']) and np.array_equal(y,t['result']['pose'])
        trials[f"L{c['level']}"] = dict(original=u,optimized=v,equal=same,archived=archived,
                reverse=reverse,old_pairs=p['pairs'],pairs=q['pairs'],hits=q['hits'],misses=q['misses'],route=p['route'],action=p['action'],max_abs=float(np.max(abs(y-w))))
    row = dict(build=build,trials=trials)
    ok = all(x['equal'] and x['archived'] for x in trials.values())
    save(d/name,dict(row,passed=ok))
    return ok


def run():
    cfg = config()
    for tag in ('pilot','repeat'):
        assert audit(PRIOR,META,tag)
    m = OUT/'manifest.json'
    assert not m.exists()
    save(m,cfg)
    meta = digest(m)
    print(datetime.now(),os.getpid(),meta,flush=True)
    stages = {}
    for tag,lo,hi in (('pilot',1700,1740),('repeat',1740,1900)):
        assert config()==cfg and digest(m)==meta
        d = OUT/tag
        d.mkdir()
        jobs = [(d,i,p,cfg['inputs'][i-1700]) for i,p in zip(range(lo,hi),selected(lo,hi),strict=True)]
        with ProcessPoolExecutor(max_workers=3) as pool:
            for n,ok in enumerate(pool.map(process,jobs),1):
                require_resources()
                save(OUT/'progress.json',dict(stage=tag,within=n,n=200,completed=lo-1700+n))
                if n==1 or n%5==0 or not ok:
                    print(datetime.now(),tag,n,ok,flush=True)
        rows = [read(d/f'{i:04}.json') for i in range(lo,hi)]
        s = summarize(rows)
        ok = all(t['equal'] for t in s.values()) and all(t['mean_ci'][1]<0 for t in s.values())
        finish(d,meta,len(rows),s,ok)
        assert audit(OUT,meta,tag)==ok
        stages[tag] = s
        print(datetime.now(),tag,ok,digest(d/'summary.json'),flush=True)
        if not ok:
            break
    finish(OUT,meta,hi-1700,stages,ok)
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    require_resources()
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
