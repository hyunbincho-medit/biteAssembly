"""E019. Replay sealed E018 pilot, evaluate new search only on additional train."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
from .study_tangent_t017 import (ROOT,STAGES,config as upstream,OUT as PRIOR,process as tangent,
                                 summarize,finish,advance,require_resources,read,save,digest,
                                 PARAMS,table,frame,selected)
from .study_motion import completed
from .strong_t017 import supported

OUT = ROOT/'E019/strong1'
PILOT = '8a0c5f3257a81038afb91f6a8124281ca7cf0d9e70357fe562a9fc08a5e13f3e'


def freeze():
    cfg = upstream()
    assert read(PRIOR/'done.json')['passed'] is False
    assert digest(PRIOR/'manifest.json')=='1a5519f7855b5ce344ff20ec9b85bf5676999f9ce03b5357d10013430f3520e3'
    assert digest(PRIOR/'summary.json')==read(PRIOR/'done.json')['summary']
    assert digest(PRIOR/'pilot/summary.json')==PILOT==read(PRIOR/'pilot/done.json')['summary']
    cfg['stages'] = [list(s) for s in STAGES]
    assert completed(PRIOR,400)==cfg
    code = {k:digest(Path(__file__).with_name(k)) for k in ('strong_t017.py','study_strong_t017.py')}
    return dict(pilot=PILOT,upstream=cfg,code=code,threshold=100,workers=3)


def screen(row,cached):
    for t in row['trials']:
        start = time.monotonic()
        if t['info']['action']=='tangent' and not supported(t['result']['stats']['contact_mm2']):
            t['result'] = t['previous']
            t['info'] = dict(t['info'],action='weak')
        t['seconds'] = time.monotonic()-start + (0 if cached else t['seconds'])
    return row


def process(job):
    d,i,pair,hashes,plane = job
    require_resources()
    cached = i<900
    src = PRIOR/'pilot' if cached else d/'raw'
    if not cached:
        tangent((src,i,pair,hashes,plane))
    name = f'{i:04}.json'
    save(d/name,screen(read(src/name),cached))


def run():
    cfg = freeze()
    path = OUT/'manifest.json'
    assert not path.exists()
    save(path,cfg)
    meta = digest(path)
    print(datetime.now(),os.getpid(),meta,flush=True)
    params = table(PARAMS)
    results = {}
    for tag,lo,hi in STAGES:
        require_resources()
        assert cfg==freeze() and meta==digest(path)
        d = OUT/tag
        d.mkdir()
        if tag=='repeat':
            (d/'raw').mkdir()
        jobs = [(d,i,p,cfg['upstream']['inputs'][i-500],frame(params[p[0].parent.name]))
                for i,p in zip(range(lo,hi),selected(lo,hi),strict=True)]
        print(datetime.now(),tag,'start',flush=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            for n,_ in enumerate(pool.map(process,jobs),1):
                save(OUT/'progress.json',dict(stage=tag,within=n,completed=lo-500+n,n=1200))
                if n==1 or n%10==0:
                    print(datetime.now(),tag,n,flush=True)
        rows = [read(d/f'{i:04}.json') for i in range(lo,hi)]
        s = summarize(rows)
        for k,v in s.items():
            v['strong'] = v.pop('recapture')
            if tag=='pilot':
                assert v['vs_anchor']['before']==read(PRIOR/'pilot/summary.json')[k]['vs_anchor']['before']
        ok = advance(s)
        finish(d,meta,len(rows),s,ok)
        results[tag] = s
        print(datetime.now(),tag,ok,digest(d/'summary.json'),flush=True)
        if not ok:
            break
    finish(OUT,meta,hi-500,results,ok)
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
