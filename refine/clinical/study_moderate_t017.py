"""E022. Additional search only where E021 preserved E014, on two train blocks."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
import numpy as np
from bitedata.refine import apply
from .study_motion import completed
from .study_route_t017 import (ROOT,OUT as PRIOR,STAGES,freeze,read,digest,save,report,
                               require_resources,advance,finish,sealed)
from .pilot import load,table,rms
from .batch import selected
from .relations import LEVELS,Measure,frame,metrics,PARAMS
from .moderate_t017 import eligible,propose

OUT = ROOT/'E022/moderate1'
META = '95f885d120bbb0ba6044386952436848a361900d490e5c65675da92575780fa2'


def config():
    cfg = completed(PRIOR,2400)
    assert cfg==freeze() and digest(PRIOR/'manifest.json')==META
    assert sealed(PRIOR,2400,META)=='aba16d051ed96eb389690954ad63a7d77267421eb27f0abedafc820f97b3940a'
    for tag,lo,hi in STAGES:
        sealed(PRIOR/tag,hi-lo,META)
        s = read(PRIOR/tag/'summary.json')
        assert s==read(PRIOR/'summary.json')[tag] and advance(s) and read(PRIOR/tag/'done.json')['passed']
    code = {k:digest(Path(__file__).with_name(k)) for k in
            ('study_moderate_t017.py','moderate_t017.py','tangent_t017.py','motion_guard.py',
             'support.py','baseline.py','relations.py','anchor_t017.py','pilot.py')}
    code['bitedata/refine.py'] = digest(Path('bitedata/refine.py'))
    return dict(inputs=cfg['inputs'],params=cfg['params'],split=cfg['split'],seed=802,
                workers=3,code=code,route=META)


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
        a,b = c['initial'],t['previous']
        old = t['result']
        start = time.monotonic()
        active = eligible(a['stats'],b['stats'])
        seconds = time.monotonic()-start
        result,info = old,dict(action='unchanged')
        if active:
            assert t['route']=='keep' and b==old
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
            if info['action']=='moderate':
                result = metrics(mesh,pred,truth,mask,plane,v)
            else:
                assert np.array_equal(previous,pred)
        trials.append(dict(level=k,info=info,seconds=seconds,result=result,anchor=b,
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
        with ProcessPoolExecutor(max_workers=3) as pool:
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
        # The paired reference named vs_anchor in this shared schema is E021.
        ok = advance(s)
        finish(d,meta,len(rows),s,ok)
        scores[tag] = s
        print(datetime.now(),tag,ok,digest(d/'summary.json'),flush=True)
        if not ok:
            break
    finish(OUT,meta,hi-500,scores,ok)
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
