"""E019: replicate the frozen search on sealed E014 fresh1..3 only after repeat passes."""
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
from .study_motion import read,require_resources,completed
from .study_recapture_t017 import check_source,PRIOR,summarize
from .study_strong_t017 import freeze,OUT as EARLIER,advance,finish
from .relations import PARAMS,LEVELS,frame,Measure,metrics
from .strong_t017 import propose
from .tangent_t017 import eligible

OUT = ROOT/'E019/fresh1'
PREVIOUS = 'd32287f2d63cb6047fb4899c91f4ee10b2441999beff796dbbf90c473c9af432'


def gates():
    cfg = completed(EARLIER,1200)
    assert cfg==freeze() and digest(EARLIER/'manifest.json')==PREVIOUS
    done = read(EARLIER/'done.json')
    assert done['summary']==digest(EARLIER/'summary.json')
    scores = read(EARLIER/'summary.json')
    for tag,n in (('pilot',400),('repeat',800)):
        p = EARLIER/tag
        stage = read(p/'done.json')
        assert stage['manifest']==PREVIOUS and stage['n']==n
        assert stage['summary']==digest(p/'summary.json') and scores[tag]==read(p/'summary.json')
        assert advance(scores[tag])==stage['passed']
    return done['passed'] and all(advance(s) for s in scores.values())


def config():
    require_resources()
    if not gates():
        raise SystemExit(77)
    cfg,checks = check_source()
    src = Path(__file__).parent
    files = {k:digest(src/k) for k in ('replicate_strong_t017.py','strong_t017.py',
                                       'study_strong_t017.py','tangent_t017.py')}
    assert len(set(map(tuple,cfg['inputs'])))==2400
    return dict(inputs=cfg['inputs'][1200:],checks=checks,code=files,previous=PREVIOUS,
                source=digest(PRIOR/'manifest.json'),seed=802,workers=3,threshold=100,
                params=cfg['params'],split=cfg['split'])


def process(job):
    d,i,pair,hashes,plane = job
    name = f'{i:04}.json'
    require_resources()
    parent = read(PRIOR/d.name/name)
    mesh = None
    trials = []
    for level,c,t in zip(LEVELS,parent['controls'],parent['trials'],strict=True):
        require_resources()
        assert level==c['level']==t['level']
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
                assert result['stats']['contact_mm2']>=100.
            else:
                assert np.array_equal(previous,pred)
        trials.append(dict(level=level,seconds=seconds,result=result,previous=b,
                           info=info,retain=t['retain']))
    save(d/name,dict(controls=parent['controls'],trials=trials))


def report(rows,src):
    summary = summarize(rows)
    original = read(src/'summary.json')
    for key,s in summary.items():
        s['strong'] = s.pop('recapture')
        assert s['vs_anchor']['before']==original[key]['vs_initial']['after']
    return summary


def run():
    cfg = config()
    path = OUT/'manifest.json'
    assert not path.exists()
    save(path,cfg)
    meta = digest(path)
    print(datetime.now(),os.getpid(),meta,flush=True)
    params = table(PARAMS)
    all_rows = []
    for block in range(3):
        require_resources()
        assert config()==cfg and digest(path)==meta
        lo = 1700+block*400
        hi = lo+400
        d = OUT/f'fresh{block+1}'
        d.mkdir()
        print(datetime.now(),d.name,'start',flush=True)
        jobs = [(d,i,p,cfg['inputs'][i-1700],frame(params[p[0].parent.name]))
                for i,p in zip(range(lo,hi),selected(lo,hi),strict=True)]
        with ProcessPoolExecutor(max_workers=3) as pool:
            for n,_ in enumerate(pool.map(process,jobs),1):
                save(OUT/'progress.json',dict(stage=d.name,within=n,completed=block*400+n,n=1200))
                if n==1 or n%10==0:
                    print(datetime.now(),d.name,n,flush=True)
        rows = [read(d/f'{i:04}.json') for i in range(lo,hi)]
        s = report(rows,PRIOR/d.name)
        finish(d,meta,len(rows),s,advance(s))
        all_rows.extend(rows)
        print(datetime.now(),d.name,digest(d/'summary.json'),flush=True)
    s = report(all_rows,PRIOR)
    finish(OUT,meta,len(all_rows),s,advance(s))
    print(datetime.now(),'complete',advance(s),flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
