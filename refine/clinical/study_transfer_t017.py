"""E026. Parity on archived L6, then a second seed and L5/L6/L7 on train only."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
import numpy as np
from bitedata.refine import apply
from .live_route_t017 import refine_pose
from .baseline import predict
from .pilot import ROOT,LEVELS,perturb,load,save,table,digest
from .relations import Measure,frame,metrics,PARAMS
from .study_motion import require_resources,completed,read
from .study_moderate_t017 import OUT as SOURCE,PRIOR,config as upstream,finish,sealed,selected
from .replay import paired
from .check_updates_t017 import check_scores

OUT = ROOT/'E026/transfer1'
META = '16928eddbaced0780024f142a03ed4368ad13b71582125a228946837943b7f18'
Q = ROOT/'E014/quality2'


def config():
    require_resources()
    cfg = completed(SOURCE,2400)
    assert cfg==upstream() and digest(SOURCE/'manifest.json')==META
    assert sealed(SOURCE,2400,META)=='9f47e530df61ea7c290fb2953233dd4cf0ede20853bb97c5aac8fb2a8ca50fb1'
    assert sealed(SOURCE/'screen',1200,META)=='fa49e36d055c3b1c0342e1ed54383cb6a99948926afe70d33c20849f6c94dd87'
    assert read(SOURCE/'done.json')['passed']
    assert LEVELS[5:8]==[(2,3),(5,5),(10,10)]
    files = ('live_route_t017','study_transfer_t017','release','retain','anchor_t017','support',
             'baseline','tangent_t017','strong_t017','bounded_t017','recapture_t017','route_t017',
             'moderate_t017','motion_guard','surface','pilot','relations','replay')
    code = {k:digest(Path(__file__).with_name(k+'.py')) for k in files}
    code['common'] = digest(Path('bitedata/refine.py'))
    return dict(source=META,split=cfg['split'],params=cfg['params'],inputs=cfg['inputs'][:1200],
                workers=3,code=code,seed=2601,parity_seed=802,levels=[5,6,7])


def parity_indices():
    # Diagnostic only. No error, quality flag or subject data enter selection.
    chosen = {k:[] for k in ('tangent','recapture','moderate','damp')}
    for i in range(500,1700):
        require_resources()
        name = f'{i:04}.json'
        a = read(SOURCE/'screen'/name)['trials'][2]
        b = read(PRIOR/'screen'/name)['trials'][2]
        k = a['info']['action']
        if k=='unchanged':
            k = b['info']['action']
            if k=='unchanged' and b['result']!=b['retain']:
                k = 'damp'
        if k in chosen and len(chosen[k])<2:
            chosen[k].append(i)
        if all(len(v)==2 for v in chosen.values()):
            return sorted(i for v in chosen.values() for i in v)
    raise ValueError('missing parity stratum')


def process(job):
    d,i,paths,hashes,axes = job
    name = f'{i:04}.json'
    require_resources()
    assert [digest(p) for p in paths]==hashes
    data = load(paths,i)
    _,(up,low),(_,ln),(u,v) = data
    t0 = time.monotonic()
    mesh = Measure(data,i)
    build = time.monotonic()-t0
    gt = np.linalg.inv(v)@u
    truth = apply(gt,up)
    _,mask,_ = mesh.evaluate(gt)
    parity = d.name=='parity'
    dirs = np.random.default_rng([802 if parity else 2601,i]).normal(size=(2,3))
    dirs /= np.linalg.norm(dirs,axis=1,keepdims=True)
    records = {}
    for k in ((6,) if parity else (5,6,7)):
        require_resources()
        initial = perturb(truth.mean(0),k,'both',*dirs)@gt
        base,_ = predict(up,low,ln,initial)
        t = time.monotonic()
        anchor,pred,info = refine_pose(mesh,low,ln,initial,require_resources)
        elapsed = time.monotonic()-t
        poses = dict(initial=initial,baseline=base,anchor=anchor,result=pred)
        r = {key:metrics(mesh,x,truth,mask,axes,v) for key,x in poses.items()}
        if parity:
            ref = read(SOURCE/'screen'/name)
            old = dict(ref['controls'][2],anchor=ref['trials'][2]['anchor'],result=ref['trials'][2]['result'])
            for key in poses:
                assert np.max(abs(poses[key]-np.array(old[key]['pose'])))<=1e-9
                assert abs(r[key]['rmse']-old[key]['rmse'])<=1e-9 and r[key]['lost']==old[key]['lost']
                assert r[key]['stats']==old[key]['stats']
        records[f'L{k}'] = dict(r,seconds=elapsed,info=info)
    save(d/name,dict(trials=records,build=build))


def score(group):
    out = {}
    for key in ('initial','baseline','anchor'):
        pairs = [(r[key],r['result']) for r in group]
        s = paired(*[np.array([[p[j]['rmse']] for p in pairs]) for j in (0,1)])
        s.update(loss_up=sum(y['lost']>x['lost'] for x,y in pairs),
                 loss_down=sum(y['lost']<x['lost'] for x,y in pairs),
                 pen_up=sum(y['stats']['suspected_mm2']>x['stats']['suspected_mm2'] for x,y in pairs))
        check_scores(pairs,s)
        out[key] = s
    return out


def summarize(d,indices):
    rows = [read(d/f'{i:04}.json') for i in indices]
    summary = {}
    flags = []
    if d.name!='parity':
        q = completed(Q,1200)
        assert q['inputs']==read(OUT/'manifest.json')['inputs']
        assert sealed(Q,1200,digest(Q/'manifest.json'))=='b3b884c71082c5a8e29f97d4d13b8bd9b55477fe068590aa377dc67aba9297d2'
        for i in indices:
            z = read(Q/f'{i:04}.json')
            assert np.isfinite(z['gap']) and z['floating']==(z['gap']>.5)
            flags.append(z['floating'])
    for k in rows[0]['trials']:
        require_resources()
        g = [r['trials'][k] for r in rows]
        s = score(g)
        s['actions'] = dict(Counter(t['info']['action'] for t in g))
        s['with_build'] = np.percentile([r['build']+r['trials'][k]['seconds'] for r in rows],[50,95]).tolist()
        if flags:
            for flag,key in ((False,'le05'),(True,'gt05')):
                part = [t for t,f in zip(g,flags,strict=True) if f==flag]
                s[key] = score(part) if part else None
        summary[k] = s
    return summary


def passed(s):
    a,b,c = [s[k]['anchor'] for k in ('L5','L6','L7')]
    return (a['new5']==0 and a['ge1']==0 and a['after']['mean']<=a['before']['mean']+.01
            and b['after']['mean']<=b['before']['mean'] and b['new5']==0
            and c['ge1']==0 and all(x['pen_up']==0 for x in (a,b,c)))


def run():
    cfg = config()
    path = OUT/'manifest.json'
    assert not path.exists()
    save(path,cfg)
    meta = digest(path)
    print(datetime.now(),os.getpid(),meta,flush=True)
    params = table(PARAMS)
    pairs = selected(500,1700)
    results = {}
    count = 0
    for tag,ids in (('parity',parity_indices()),('pilot',range(500,600)),('repeat',range(600,900))):
        assert config()==cfg and digest(path)==meta
        d = OUT/tag
        d.mkdir()
        jobs = [(d,i,pairs[i-500],cfg['inputs'][i-500],frame(params[pairs[i-500][0].parent.name])) for i in ids]
        with ProcessPoolExecutor(max_workers=3) as pool:
            for n,_ in enumerate(pool.map(process,jobs),1):
                require_resources()
                count += 1
                save(OUT/'progress.json',dict(stage=tag,within=n,completed=count,n=408))
                if n==1 or n%5==0:
                    print(datetime.now(),tag,n,flush=True)
        s = summarize(d,ids)
        ok = tag=='parity' or passed(s)
        finish(d,meta,len(ids),s,ok)
        results[tag] = s
        print(datetime.now(),tag,ok,digest(d/'summary.json'),flush=True)
        if not ok:
            break
    finish(OUT,meta,count,results,ok)
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
