"""E028. Exact surface cache comparison on a fixed train prefix, paired by case and level."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import fcntl
import os
import time
import numpy as np
from .study_transfer_t017 import (ROOT,SOURCE,config as upstream,require_resources,read,digest,load,
                                  selected,Measure,finish,completed,sealed,save)
from .study_band_tree_t017 import OUT as SPEED,config as checks
from .fast_live_t017 import refine_pose as original
from .cached_surface_t017 import refine_pose as optimized

PREVIOUS = ROOT/'E027/fast1'
OUT = ROOT/'E028/cache1'


def config():
    from .study_fast_live_t017 import config as previous_config
    require_resources()
    assert completed(PREVIOUS,200)==previous_config()
    meta = digest(PREVIOUS/'manifest.json')
    assert meta=='0795584c9b45c8f3ad7d3cc717c3798985efa69fc2d044007bc2a8920341efae'
    sealed(PREVIOUS,200,meta)
    assert read(PREVIOUS/'done.json')['passed']
    for tag,n in (('pilot',40),('repeat',160)):
        sealed(PREVIOUS/tag,n,meta)
        scores = read(PREVIOUS/tag/'summary.json')
        assert scores==read(PREVIOUS/'summary.json')[tag]
        assert all(s['equal'] for s in scores.values()) and scores['L6']['mean_ci'][1]<0
    cfg = upstream()
    assert completed(SPEED,71)==checks()
    meta = digest(SPEED/'manifest.json')
    assert sealed(SPEED,71,meta)=='1bca7fef869d3991a13c9b398580770a596f2d9b1aedf5bcfdd1c62ec43c16a7'
    assert read(SPEED/'done.json')['passed']
    assert sealed(SOURCE/'repeat',1200,cfg['source'])=='e9b2006e76eb91c9b7ae833f18b7f0954c0effab82158681a4ba0721420108a4'
    inputs = read(SOURCE/'manifest.json')['inputs'][1200:1400]
    assert len(set(map(tuple,inputs)))==200 and not set(map(tuple,inputs)).intersection(map(tuple,cfg['inputs']))
    code = {k:digest(Path(__file__).with_name(k)) for k in
            ('fast_live_t017.py','study_cache_t017.py','cached_surface_t017.py','study_fast_live_t017.py')}
    return dict(previous=digest(PREVIOUS/'summary.json'),source=cfg['source'],split=cfg['split'],inputs=inputs,code=code,
                upstream=cfg['code'],speed=meta,workers=3,seed=802,levels=[4,6])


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
        same = (np.array_equal(x,z) and np.array_equal(y,w) and
                all(p[k]==q[k] for k in ('route','action')))
        archived = np.array_equal(x,t['anchor']['pose']) and np.array_equal(y,t['result']['pose'])
        trials[f"L{c['level']}"] = dict(original=u,optimized=v,equal=same,archived=archived,
                reverse=reverse,hits=q['hits'],misses=q['misses'],route=p['route'],action=p['action'],max_abs=float(np.max(abs(y-w))))
    row = dict(build=build,trials=trials)
    ok = all(x['equal'] and x['archived'] for x in trials.values())
    save(d/name,dict(row,passed=ok))
    return ok


def summarize(rows):
    s = {}
    for k in ('L4','L6'):
        a,b = [np.array([r['build']+r['trials'][k][field] for r in rows]) for field in ('original','optimized')]
        delta = b-a
        idx = np.random.default_rng(17).integers(0,len(a),size=(2000,len(a)))
        def times(v):
            return [float(v.mean()),*np.percentile(v,[50,95]).tolist()]
        s[k] = dict(hits=sum(r['trials'][k]['hits'] for r in rows),
                    misses=sum(r['trials'][k]['misses'] for r in rows),before=times(a),after=times(b),median_ratio=np.median(a/b),
                    mean_ci=np.percentile(delta[idx].mean(1),[2.5,97.5]).tolist(),
                    equal=all(r['trials'][k]['equal'] and r['trials'][k]['archived'] for r in rows))
    return s


def run():
    cfg = config()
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
        stages[tag] = s
        print(datetime.now(),tag,ok,digest(d/'summary.json'),flush=True)
        if not ok:
            break
    finish(OUT,meta,hi-1700,stages,ok)
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
