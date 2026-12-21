"""T-017 E010. Frozen replay followed by disjoint train stress testing."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from bitedata import SPLIT_CSV
from meditmesh import DEFAULT_SETS_CSV
from .batch import selected, available
from .gap import aggregate
from .motion_guard import guard
from .pilot import ROOT, digest, load, save, table
from .relations import PARAMS, LEVELS, Measure, frame
from .replay import paired
from .retain import decide
from .study_release import run_case, stop

BASE = ROOT/'E010'
OLD = ROOT/'E008/release1'
PREV = ROOT/'E009/retain1'
LIMIT = 1.8


def read(p):
    return json.loads(p.read_text())


def require_resources():
    if stop():
        raise SystemExit(75)
    if not available():
        raise SystemExit(76)


def completed(folder, n):
    done = read(folder/'done.json')
    assert done['n']==n and done['manifest']==digest(folder/'manifest.json')
    assert (folder/'exit').read_text().strip()=='0'
    return read(folder/'manifest.json')


def evaluate(job):
    out,i,paths,hashes,plane = job
    require_resources()
    start = time.monotonic()
    name = f'{i:04}.json'
    target = out/name
    if target.exists():
        assert len(read(target)['trials'])==3
        return i
    assert [digest(p) for p in paths]==hashes
    if i<100:
        ref = read(OLD/name)
        prior = read(PREV/name)['trials']
    else:
        if not run_case((out/'reference',i,paths,hashes,plane,None)):
            raise SystemExit(75 if stop() else 76)
        ref = read(out/'reference'/name)
    require_resources()
    data = load(paths,i)
    up = data[1][0]
    if i>=100:
        mesh = Measure(data,i)
    trials = []
    for j,(control,release) in enumerate(zip(ref['controls'],ref['trials'],strict=True)):
        require_resources()
        assert control['level']==release['level']==LEVELS[j]
        initial = control['initial']
        base = control['baseline']
        proposal = release['result']
        pose = np.array(initial['pose'])
        if i<100:
            assert prior[j]['level']==LEVELS[j]
            candidate = prior[j]['result']
            assert candidate in (base,proposal)
        elif release['info'].get('action')=='release':
            keep,_ = decide(mesh,pose,np.array(base['pose']),np.array(proposal['pose']))
            candidate = proposal if keep else base
        else:
            candidate = proposal
        t = time.monotonic()
        final,info = guard(up,pose,candidate['pose'],LIMIT)
        elapsed = time.monotonic()-t
        result = initial if info['fallback'] else candidate
        np.testing.assert_allclose(final,result['pose'],atol=1e-10,rtol=0)
        if LEVELS[j]==0:
            assert abs(candidate['rmse']-info['motion_mm'])<1e-8
            assert result['rmse']<=LIMIT+1e-8
        trials.append(dict(level=LEVELS[j],result=result,retain=candidate,release=proposal,
                           info=info,seconds=elapsed))
    save(target,dict(controls=ref['controls'],trials=trials,total=time.monotonic()-start))
    return i


def report(out, indices):
    rows = [read(out/f'{i:04}.json') for i in indices]
    summary = aggregate([dict(trials=r['controls']) for r in rows],rows)
    for j,level in enumerate(LEVELS):
        s = summary[f'L{level}']
        group = [r['trials'][j] for r in rows]
        s['motion'] = s.pop('gap')
        s['guard_seconds'] = s.pop('timing')
        s['fallback'] = sum(x['info']['fallback'] for x in group)
        for key in ('retain','release'):
            before,after = [[x[k] for x in group] for k in (key,'result')]
            score = paired(*[np.array([[r['rmse']] for r in a]) for a in (before,after)])
            score['more_lost'] = sum(y['lost']>x['lost'] for x,y in zip(before,after))
            score['less_lost'] = sum(y['lost']<x['lost'] for x,y in zip(before,after))
            s['vs_'+key] = score
        assert s['vs_initial']['n']==len(indices)
    save(out/'summary.json',summary)


def main(tag):
    require_resources()
    out = BASE/tag
    train = tag=='motion1'
    indices = range(100) if train else range(100,500)
    archived = completed(OLD,100)
    previous = completed(PREV,100)
    assert previous['source']==digest(OLD/'manifest.json')
    assert digest(SPLIT_CSV)==archived['split'] and digest(PARAMS)==archived['params']
    code = {k:digest(Path(__file__).with_name(k)) for k in previous['code']}
    assert code==previous['code']
    for filename in ['bitedata/refine.py','bitedata/sampling.py','meditmesh/reader.py']:
        p = Path(filename)
        assert digest(p)==archived['code'][p.name]
        code[filename] = digest(p)
    for name in ('motion_guard.py','study_motion.py'):
        code[name] = digest(Path(__file__).with_name(name))
    if train:
        hashes = archived['inputs']
        assert previous['prior']==[digest(OLD/f'{i:04}.json') for i in indices]
        source = [digest(PREV/f'{i:04}.json') for i in indices]
    else:
        first = completed(BASE/'motion1',100)
        assert first['code']==code and first['limit']==LIMIT
        assert read(BASE/'motion1/summary.json')['L0']['vs_initial']['max_delta']<=LIMIT+1e-8
        src = ROOT/'E003/train500'
        source = digest(src/'manifest.json')
        assert read(src/'done.json')['manifest']==source
        hashes = read(src/'manifest.json')['inputs']
        assert len(set(map(tuple,hashes+archived['inputs'])))==500
        (out/'reference').mkdir(exist_ok=True)
    files = selected(indices.start,indices.stop)
    assert len(files)==len(indices)==len(hashes)
    cfg = dict(code=code,source=source,inputs=hashes,indices=list(indices),workers=4,limit=LIMIT,
               split=digest(SPLIT_CSV),sets=digest(DEFAULT_SETS_CSV),params=digest(PARAMS),
               levels=list(LEVELS),seed=1704 if train else 802,previous=digest(PREV/'manifest.json'))
    meta = out/'manifest.json'
    if meta.exists():
        assert read(meta)==cfg
    else:
        save(meta,cfg)
    print(datetime.now(),tag,os.getpid(),digest(meta),flush=True)
    params = table(PARAMS)
    jobs = [(out,i,p,h,frame(params[p[0].parent.name])) for i,p,h in zip(indices,files,hashes,strict=True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for n,i in enumerate(pool.map(evaluate,jobs),1):
            save(out/'progress.json',dict(completed=n,n=len(indices)))
            print(datetime.now(),tag,n,'/',len(indices),flush=True)
    require_resources()
    report(out,indices)
    save(out/'done.json',dict(n=len(indices),finished=str(datetime.now()),manifest=digest(meta),
                              summary=digest(out/'summary.json')))


if __name__=='__main__':
    tag = sys.argv[1]
    assert tag in ('motion1','motion400')
    with (BASE/'motion.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(tag)
