"""E021. Replay only completed E019/E020 stages against identical E014 inputs."""
from datetime import datetime
from pathlib import Path
import fcntl
import os
import numpy as np
from .study_recapture_t017 import PRIOR,ROOT,check_source,summarize,read,require_resources,save,digest
from .study_tangent_t017 import advance,finish
from .check_strata_t017 import sealed
from .check_strong_t017 import OUT as STRONG, META as SM
from .check_replica_t017 import OUT as FRESH,META as FM
from .check_bounded_t017 import OUT as BOUND,META as BM
from .route_t017 import branch

OUT = ROOT/'E021/route1'
STAGES = (('screen',500,1700),('repeat',1700,2900))


def freeze():
    cfg,checks = check_source()
    for p,meta,h in [(STRONG,SM,'834b39cbd31a1d5471b880fbb0f78a83297e15dc1f44f82d696a7b3bd0fabc89'),
                     (FRESH,FM,'4fec599f09708cb1812472d26a4bf52f8e7068950f4d531e309396db7c94b5bf')]:
        assert (p/'exit').read_text().strip()=='0' and digest(p/'manifest.json')==meta
        assert sealed(p,1200,meta)==h and read(p/'done.json')['passed']
    assert digest(BOUND/'manifest.json')==BM
    assert sealed(BOUND/'screen',1200,BM)=='7edc80b6b149bc6dba9cfa48a9753c8b2a1c9fe559aa19bcd0356479aed8dd62'
    assert sealed(BOUND/'repeat',1200,BM)=='73b6bb2ddcbc212615c4fb1d267278b8a30f87f074d3095dff9c98bd7d267cf1'
    a,b,c = [read(p/'manifest.json') for p in (STRONG,FRESH,BOUND)]
    assert cfg['inputs']==a['upstream']['inputs']+b['inputs']==c['inputs'][:2400]
    for x in (a['upstream'],b,c):
        assert x['split']==cfg['split'] and x['seed']==802 and x['params']==cfg['params']
    for p in (STRONG/'pilot',STRONG/'repeat',BOUND/'screen',BOUND/'repeat'):
        assert read(p/'done.json')['passed']
    for x in (a,b,c):
        for k,v in x['code'].items():
            assert digest(Path(__file__).with_name(k))==v
    code = {k:digest(Path(__file__).with_name(k)) for k in
            ('route_t017.py','study_route_t017.py','study_recapture_t017.py','study_tangent_t017.py','replay.py')}
    return dict(inputs=cfg['inputs'],checks=checks,split=cfg['split'],params=cfg['params'],
                strong=SM,fresh=FM,bounded=BM,code=code,seed=802)


def sources(i):
    name = f'{i:04}.json'
    tag = 'screen' if i<1700 else f'fresh{1+(i-1700)//400}'
    strong = STRONG/('pilot' if i<900 else 'repeat') if i<1700 else FRESH/tag
    bound = BOUND/('screen' if i<1700 else 'repeat')
    ref,s,b = [read(p/name) for p in (PRIOR/tag,strong,bound)]
    assert ref['controls']==s['controls']==b['controls']
    if i<900:
        raw = read(ROOT/'E018/tangent1/pilot'/name)
        assert raw['controls']==ref['controls']
        for t,u in zip(s['trials'],raw['trials'],strict=True):
            t['seconds'] += u['seconds']
    if i<1700:
        raw = read(ROOT/'E015/recapture1/screen'/name)
        assert raw['controls']==ref['controls']
        for t,u in zip(b['trials'],raw['trials'],strict=True):
            t['seconds'] += u['seconds']
    return ref,s,b


def combine(ref,strong,bounded):
    trials = []
    for k,c,t,s,b in zip((0,4,6),ref['controls'],ref['trials'],strong['trials'],bounded['trials'],strict=True):
        assert k==c['level']==t['level']==s['level']==b['level']
        assert t['result']==s['previous']==b['previous'] and t['retain']==s['retain']==b['retain']
        mode = branch(c['initial']['stats'],t['result']['stats'])
        for label,x in (('strong',s),('bounded',b)):
            assert (x['info']['action']!='unchanged')==(mode==label)
            if mode!=label:
                assert x['result']==t['result']
        x = s if mode=='strong' else b
        trials.append(dict(x,route=mode,seconds=b['seconds']+s['seconds']))
    return dict(controls=ref['controls'],trials=trials)


def report(rows):
    summary = summarize(rows)
    for j,k in enumerate(('L0','L4','L6')):
        s = summary[k]
        s['route'] = s.pop('recapture')
        sec = [r['trials'][j]['seconds'] for r in rows]
        s['seconds'] = [float(np.mean(sec)),*np.percentile(sec,[50,90,95,99]).tolist()]
    return summary


def run():
    cfg = freeze()
    file = OUT/'manifest.json'
    assert not file.exists()
    save(file,cfg)
    meta = digest(file)
    print(datetime.now(),os.getpid(),meta,flush=True)
    stages = {}
    for tag,lo,hi in STAGES:
        assert freeze()==cfg and digest(file)==meta
        d = OUT/tag
        d.mkdir()
        rows = []
        for i in range(lo,hi):
            require_resources()
            name = f'{i:04}.json'
            save(d/name,combine(*sources(i)))
            rows.append(read(d/name))
            save(OUT/'progress.json',dict(stage=tag,within=len(rows),n=2400,completed=i-499))
            if len(rows)==1 or len(rows)%100==0:
                print(datetime.now(),tag,len(rows),flush=True)
        s = report(rows)
        stages[tag] = s
        ok = advance(s)
        finish(d,meta,len(rows),s,ok)
        print(datetime.now(),tag,ok,digest(d/'summary.json'),flush=True)
        if not ok:
            break
    finish(OUT,meta,hi-500,stages,ok)
    print(datetime.now(),'complete',ok,flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
