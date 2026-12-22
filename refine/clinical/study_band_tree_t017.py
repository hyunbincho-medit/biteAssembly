"""E024. Matched CPU timings of the E022 six solves only on sealed train data."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
import numpy as np
import scipy
from .study_moderate_t017 import (OUT as SOURCE,ROOT,config as upstream,read,require_resources,
                                   save,digest,sealed,finish,load,Measure,selected)
from .moderate_t017 import eligible
from .tangent_t017 import offsets
from .support import inspect_pose
from .baseline import predict as original
from .band_tree_t017 import predict as shortened

OUT = ROOT/'E024/band1'
META = '16928eddbaced0780024f142a03ed4368ad13b71582125a228946837943b7f18'


def config():
    require_resources()
    cfg = upstream()
    assert digest(SOURCE/'manifest.json')==META and cfg==read(SOURCE/'manifest.json')
    assert sealed(SOURCE/'screen',1200,META)=='fa49e36d055c3b1c0342e1ed54383cb6a99948926afe70d33c20849f6c94dd87'
    files = ('band_tree_t017.py','study_band_tree_t017.py','support.py','baseline.py',
             'moderate_t017.py','tangent_t017.py','study_moderate_t017.py')
    code = {k:digest(Path(__file__).with_name(k)) for k in files}
    code['refine'] = digest(Path('bitedata/refine.py'))
    return dict(source=META,inputs=cfg['inputs'][:1200],split=cfg['split'],seed=802,code=code,
                workers=1,numpy=np.__version__,scipy=scipy.__version__,band=3.,min_speed=1.25)


def active():
    indices = []
    for i in range(500,1700):
        require_resources()
        r = read(SOURCE/'screen'/f'{i:04}.json')
        c,t = r['controls'][2],r['trials'][2]
        assert c['level']==t['level']==6
        use = eligible(c['initial']['stats'],t['anchor']['stats'])
        assert use==(t['info']['action']!='unchanged')
        if use:
            indices.append(i)
    assert len(indices)==71
    return indices


def timed_pair(up,low,ln,seed,reverse):
    measurements = {}
    order = [('original',original),('shortened',shortened)]
    for tag,fn in order[::-1] if reverse else order:
        require_resources()
        start = time.perf_counter()
        pose,info = fn(up,low,ln,seed)
        elapsed = time.perf_counter()-start
        measurements[tag] = (elapsed,pose,info)
    a,x,u = measurements['original']
    b,y,v = measurements['shortened']
    return dict(original=a,shortened=b,equal=bool(np.array_equal(x,y) and u==v),
                max_abs=float(np.max(abs(x-y))),reverse=reverse)


def process(i,pair,hashes):
    require_resources()
    assert [digest(p) for p in pair]==hashes
    data = load(pair,i)
    mesh = Measure(data,i)
    low,ln = data[1][1],data[2][1]
    r = read(SOURCE/'screen'/f'{i:04}.json')
    old = r['trials'][2]['anchor']
    end = np.array(old['pose'])
    assert mesh.evaluate(end)[0]==old['stats']
    q,_,_,n,valid,_ = inspect_pose(mesh.up,mesh.un,mesh.mask,mesh.lower,end)
    shifts = offsets(q[valid],n[valid])
    assert len(shifts)==6
    pairs = []
    for j,delta in enumerate(shifts):
        seed = end.copy()
        seed[:3,3] += delta
        pairs.append(timed_pair(mesh.up,low,ln,seed,bool((j+i)%2)))
        if not pairs[-1]['equal']:
            break
    return dict(pairs=pairs,passed=all(v['equal'] for v in pairs))


def stats(rows):
    totals = np.array([[sum(x[k] for x in r['pairs']) for k in ('original','shortened')] for r in rows])
    a,b = totals.T
    delta = b-a
    idx = np.random.default_rng(17).integers(0,len(rows),size=(2000,len(rows)))
    return dict(n=len(rows),solves=sum(len(r['pairs']) for r in rows),
                equal=all(r['passed'] for r in rows),max_abs=max(x['max_abs'] for r in rows for x in r['pairs']),
                before=np.median(a),after=np.median(b),speed=np.median(a/b),
                delta_ci=np.percentile(delta[idx].mean(1),[2.5,97.5]).tolist())


def run():
    cfg = config()
    m = OUT/'manifest.json'
    assert not m.exists()
    save(m,cfg)
    meta = digest(m)
    print(datetime.now(),os.getpid(),meta,flush=True)
    indices,pairs = active(),selected(500,1700)
    summary = {}
    count = 0
    for tag,part in (('pilot',indices[:12]),('repeat',indices[12:])):
        assert config()==cfg and digest(m)==meta
        d = OUT/tag
        d.mkdir()
        rows = []
        for i in part:
            data = process(i,pairs[i-500],cfg['inputs'][i-500])
            save(d/f'{i:04}.json',data)
            rows.append(data)
            count += 1
            save(OUT/'progress.json',dict(completed=count,n=71,stage=tag,within=len(rows)))
            print(datetime.now(),tag,len(rows),data['passed'],flush=True)
            if not data['passed']:
                break
        s = stats(rows)
        ok = s['equal'] and s['speed']>=cfg['min_speed'] and s['delta_ci'][1]<0
        finish(d,meta,len(rows),s,ok)
        summary[tag] = s
        if not ok:
            break
    finish(OUT,meta,count,summary,ok)
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
