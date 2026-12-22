"""E016. Evaluate the frozen E014 screen and an independently gated replication."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
import sys
import time
import numpy as np
from bitedata.refine import apply
from .batch import selected
from .pilot import ROOT, digest, save, table, load, rms
from .relations import PARAMS, LEVELS, Measure, frame, metrics
from .study_motion import require_resources, read, completed
from .study_anchor_t017 import OUT as PRIOR, verify
from .study_recapture_t017 import summarize, check_source, SOURCE
from .relax_t017 import eligible, propose, STEPS

BASE = ROOT/'E016'
SCREEN = '28f84dcfd39c7b67a459e460b4c92881ea10e34a04418ba42663f9a5a2cd78b9'


def advance(summary):
    a,b,c = (summary[k]['vs_anchor'] for k in ('L0','L4','L6'))
    return (all(p['new5']==0 and p['ge05']==0 for p in (a,b,c))
            and all(p['after']['mean']<p['before']['mean'] for p in (a,b))
            and c['after']['mean']<=c['before']['mean']+.001
            and c['loss_up']<=c['loss_down'])


def freeze(tag):
    require_resources()
    verify()
    assert digest(PRIOR/'manifest.json')==SOURCE
    cfg = read(PRIOR/'manifest.json')
    for k,v in cfg['code'].items():
        assert digest(Path(__file__).with_name(k))==v
    code = {k:digest(Path(__file__).with_name(k)) for k in
            ('relax_t017.py','study_relax_t017.py','study_recapture_t017.py','replay.py','surface.py')}
    if tag=='screen1':
        start = 500
        src = PRIOR/'screen'
        done = read(src/'done.json')
        assert done['n']==1200 and done['manifest']==SOURCE and done['summary']==SCREEN
    else:
        assert tag=='fresh1'
        check_source()
        old = BASE/'screen1'
        assert completed(old,1200)['code']==code
        done = read(old/'done.json')
        assert done['summary']==digest(old/'summary.json')
        assert done['passed'] and advance(read(old/'summary.json'))
        start,src = 1700,PRIOR
    assert cfg['inputs']==read(ROOT/'E003/remaining/manifest.json')['inputs'][:2400]
    assert read(src/'done.json')['summary']==digest(src/'summary.json')
    return dict(code=code,source=SOURCE,ref=digest(src/'summary.json'),start=start,seed=802,
                steps=list(STEPS),inputs=cfg['inputs'][start-500:start+700],split=cfg['split'],
                params=cfg['params'],workers=1)


def process(i,paths,hashes,params):
    src = PRIOR/('screen' if i<1700 else f'fresh{1+(i-1700)//400}')
    prior = read(src/f'{i:04}.json')
    mesh = None
    trials = []
    for level,c,t in zip(LEVELS,prior['controls'],prior['trials'],strict=True):
        require_resources()
        assert c['level']==t['level']==level
        initial,prev = c['initial'],t['result']
        start = time.monotonic()
        active = eligible(initial['stats'],prev['stats'])
        seconds = time.monotonic()-start
        info,result = dict(action='unchanged'),prev
        if active:
            if mesh is None:
                assert [digest(p) for p in paths]==hashes
                data = load(paths,i)
                mesh = Measure(data,i)
                u,l = data[-1]
                gt = np.linalg.inv(l)@u
                truth = apply(gt,mesh.up)
                _,mask,_ = mesh.evaluate(gt)
                plane = frame(params[paths[0].parent.name])
            a,b = np.array(initial['pose']),np.array(prev['pose'])
            for p,x in ((a,initial),(b,prev)):
                assert mesh.evaluate(p)[0]==x['stats']
                assert abs(rms(apply(p,mesh.up),truth)-x['rmse'])<1e-8
            start = time.monotonic()
            pose,info = propose(mesh,a,b)
            seconds += time.monotonic()-start
            if info['action']=='relax':
                result = metrics(mesh,pose,truth,mask,plane,l)
            else:
                assert np.array_equal(pose,b)
        trials.append(dict(level=level,seconds=seconds,result=result,info=info,
                           retain=t['retain'],previous=prev))
    return dict(controls=prior['controls'],trials=trials)


def run(tag):
    out = BASE/tag
    cfg = freeze(tag)
    meta = out/'manifest.json'
    assert not meta.exists()
    save(meta,cfg)
    fixed = digest(meta)
    print(datetime.now(),os.getpid(),tag,fixed,flush=True)
    params = table(PARAMS)
    first = cfg['start']
    pairs = selected(first,first+1200)
    for n,(paths,hashes) in enumerate(zip(pairs,cfg['inputs'],strict=True),1):
        i = first+n-1
        save(out/f'{i:04}.json',process(i,paths,hashes,params))
        save(out/'progress.json',dict(completed=n,n=1200))
        if n==1 or n%100==0:
            print(datetime.now(),tag,n,flush=True)
    assert cfg==freeze(tag) and fixed==digest(meta)
    rows = [read(out/f'{i:04}.json') for i in range(first,first+1200)]
    summary = summarize(rows)
    ref = read((PRIOR/'screen' if first==500 else PRIOR)/'summary.json')
    for k,v in summary.items():
        assert v['vs_anchor']['before']==ref[k]['vs_initial']['after']
        v['relax'] = v.pop('recapture')
    require_resources()
    save(out/'summary.json',summary)
    passed = advance(summary)
    save(out/'done.json',dict(manifest=fixed,summary=digest(out/'summary.json'),n=len(rows),passed=passed))
    print(datetime.now(),'complete',passed,flush=True)


if __name__=='__main__':
    tag, = sys.argv[1:]
    assert tag in ('screen1','fresh1')
    with (BASE/tag/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(tag)
