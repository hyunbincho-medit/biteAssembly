"""Frozen E014. Cached train screen, then three disjoint full train blocks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time

import numpy as np
from bitedata.refine import apply
from .anchor_t017 import rotation_angle, eligible, propose
from .batch import selected
from .gap import aggregate
from .pilot import ROOT, digest, load, save, table, rms
from .relations import LEVELS, PARAMS, Measure, frame, metrics
from .replay import paired
from .study_gate_t017 import verify, OUT as GATE, SOURCE
from .study_motion import read, require_resources, completed, evaluate

OUT = ROOT/'E014/anchor1'
STAGES = [('screen',500,1700),('fresh1',1700,2100),('fresh2',2100,2500),('fresh3',2500,2900)]


def process(job):
    directory,i,paths,hashes,plane = job
    require_resources()
    name = f'{i:04}.json'
    if i < 1700:
        raw = SOURCE/f'block{1+(i-500)//400}'/'raw'
    else:
        raw = directory/'raw'
        assert evaluate((raw,i,paths,hashes,plane))==i
    src = read(raw/name)
    ref = read(raw/'reference'/name)
    assert src['controls']==ref['controls']
    mesh = None
    trials = []
    for level,c,t,r in zip(LEVELS,src['controls'],src['trials'],ref['trials'],strict=True):
        require_resources()
        assert level==c['level']==t['level']==r['level']
        first = r['info'].get('first',{})
        start = np.array(c['initial']['pose'])
        end = np.array(t['retain']['pose'])
        motion = t['info']['motion_mm']
        t0 = time.monotonic()
        angle = rotation_angle(start,end)
        active = eligible(first,motion,angle)
        seconds = time.monotonic()-t0
        result = t['retain']
        info = dict(action='unchanged',angle=angle)
        if active:
            if mesh is None:
                assert [digest(p) for p in paths]==hashes
                data = load(paths,i)
                mesh = Measure(data,i)
                u,l = data[-1]
                gt = np.linalg.inv(l)@u
                truth = apply(gt,mesh.up)
                stats,mask,_ = mesh.evaluate(gt)
                assert stats==ref['gt']
            assert abs(rms(apply(end,mesh.up),apply(start,mesh.up))-motion)<1e-8
            assert abs(rms(apply(end,mesh.up),truth)-result['rmse'])<1e-8
            t0 = time.monotonic()
            final,info = propose(mesh,start,end,first,motion)
            seconds += time.monotonic()-t0
            if info['action']=='damp':
                result = metrics(mesh,final,truth,mask,plane,l)
                assert result['stats']['suspected_mm2']<=t['retain']['stats']['suspected_mm2']
            else:
                assert np.array_equal(final,end)
        trials.append(dict(level=level,info=info,seconds=seconds,result=result,retain=t['retain']))
    save(directory/name,dict(controls=src['controls'],trials=trials))


def report(rows):
    require_resources()
    summary = aggregate([dict(trials=r['controls']) for r in rows],rows)
    for j,level in enumerate(LEVELS):
        s = summary[f'L{level}']
        s['anchor'] = s.pop('gap')
        s['additional'] = s.pop('timing')
        g = [r['trials'][j] for r in rows]
        s['actions'] = dict(Counter(t['info']['action'] for t in g))
        s['vs_retain'] = paired(*[np.array([[t[k]['rmse']] for t in g]) for k in ('retain','result')])
        for key in ('baseline','retain'):
            before = [r['controls'][j]['baseline'] for r in rows] if key=='baseline' else [t[key] for t in g]
            changes = [t['result']['lost']-old['lost'] for t,old in zip(g,before)]
            s['vs_'+key].update(loss_up=sum(v>0 for v in changes),loss_down=sum(v<0 for v in changes))
    return summary


def passed(summary):
    a,b,c = (summary[k]['vs_retain'] for k in ('L0','L4','L6'))
    return (a['after']['mean'] < a['before']['mean'] and b['after']['mean']<=b['before']['mean']
            and c['new5']==0 and c['after']['mean']<=c['before']['mean']+.01)


def finish(folder,summary,n,manifest,**more):
    require_resources()
    save(folder/'summary.json',summary)
    save(folder/'done.json',dict(n=n,manifest=digest(manifest),summary=digest(folder/'summary.json'),**more))
    assert read(folder/'done.json')['summary']==digest(folder/'summary.json')


def run():
    require_resources()
    cfg = completed(GATE,1200)
    assert cfg['checks']==verify() and digest(GATE/'summary.json')==read(GATE/'done.json')['summary']
    assert digest(GATE/'summary.json')=='3e8ef52b4d41b8eb5e3cc74b0f8d41bfdc2afe42946e4b212d53e0b315536ec1'
    prev = read(SOURCE/'manifest.json')
    hashes = read(ROOT/'E003/remaining/manifest.json')['inputs'][:2400]
    assert len(set(map(tuple,hashes)))==len(hashes)==2400
    code = {k:digest(Path(__file__).with_name(k)) for k in
            ('study_anchor_t017.py','anchor_t017.py','study_gate_t017.py','study_motion.py','study_supported.py')}
    manifest = OUT/'manifest.json'
    assert not manifest.exists()
    save(manifest,dict(source=digest(SOURCE/'manifest.json'),gate=digest(GATE/'summary.json'),
                       stages=STAGES,workers=4,code=code,seed=802,inputs=hashes,levels=list(LEVELS),
                       split=prev['split'],params=prev['params']))
    fixed = digest(manifest)
    print(datetime.now(),os.getpid(),fixed,flush=True)
    params = table(PARAMS)
    fresh = []
    for tag,start,end in STAGES:
        require_resources()
        assert digest(manifest)==fixed
        d = OUT/tag
        d.mkdir()
        if tag!='screen':
            (d/'raw/reference').mkdir(parents=True)
        pairs = selected(start,end)
        jobs = [(d,i,p,hashes[i-500],frame(params[p[0].parent.name]))
                for i,p in zip(range(start,end),pairs,strict=True)]
        print(datetime.now(),tag,'start',flush=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            for n,_ in enumerate(pool.map(process,jobs),1):
                save(OUT/'progress.json',dict(stage=tag,completed=start-500+n,n=2400,within=n))
                if n==1 or n%10==0:
                    print(datetime.now(),tag,n,flush=True)
        rows = [read(d/f'{i:04}.json') for i in range(start,end)]
        summary = report(rows)
        if tag=='screen':
            for key,s in summary.items():
                assert s['vs_retain']['before']==read(SOURCE/'summary.json')[key]['vs_retain']['before']
        finish(d,summary,len(rows),manifest)
        print(datetime.now(),tag,digest(d/'summary.json'),flush=True)
        if tag=='screen' and not passed(summary):
            finish(OUT,summary,len(rows),manifest,decision='screen_rejected',fresh=0)
            print(datetime.now(),'screen_rejected',flush=True)
            return
        if tag!='screen':
            fresh.extend(rows)
    assert len(fresh)==1200
    finish(OUT,report(fresh),len(fresh),manifest,decision='completed',screen=1200)
    print(datetime.now(),'complete',flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
