"""Frozen E008/E009 live comparison on the second validation block."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
from bitedata import SPLIT_CSV
from meditmesh import DEFAULT_DATA_ROOT, DEFAULT_SETS_CSV
from .batch import available
from .gap import aggregate
from .pilot import ROOT, digest, load, save, table
from .relations import PARAMS, LEVELS, Measure, frame
from .replay import paired
from .retain import decide, refine_pose
from .study_release import run_case, stop, summarize

OUT = ROOT/'E009/fresh1'
REF = OUT/'reference'
INDICES = range(100,200)


def read(p):
    return json.loads(p.read_text())


def execute(job):
    _,i,paths,_,_,_ = job
    f = OUT/f'{i:04}.json'
    if stop() or not available() or not run_case(job):
        return False
    if f.exists():
        return len(read(f)['trials'])==len(LEVELS)
    ref = read(REF/f.name)
    data = load(paths,i)
    _,(up,low),(un,ln),_ = data
    start = time.monotonic()
    mesh = Measure(data,i)
    build = time.monotonic()-start
    trials = []
    for old,new in zip(ref['controls'],ref['trials'],strict=True):
        if stop() or not available():
            return False
        init = np.array(old['initial']['pose'])
        start = time.monotonic()
        actual,info = refine_pose(up,low,un,ln,mesh,init)
        seconds = time.monotonic()-start
        expected = new['result']
        if new['info'].get('action')=='release':
            base = old['baseline']
            ok,gate = decide(mesh,init,np.array(base['pose']),np.array(expected['pose']))
            assert info['gate']==gate
            if not ok:
                expected = base
        np.testing.assert_allclose(actual,expected['pose'],atol=1e-8,rtol=0)
        trials.append(dict(level=old['level'],seconds=seconds,info=info,result=expected))
    save(f,dict(build=build,trials=trials))
    return True


def report():
    refs,rows = [[read(d/f'{i:04}.json') for i in INDICES] for d in (REF,OUT)]
    save(REF/'summary.json',summarize(refs))
    controls = [dict(trials=r['controls']) for r in refs]
    summary = aggregate(controls,rows)
    for j,level in enumerate(LEVELS):
        s = summary[f'L{level}']
        s['retain'] = s.pop('gap')
        s['with_build_median'] = np.median([r['build']+r['trials'][j]['seconds'] for r in rows])
        logs = [r['trials'][j]['info'] for r in rows]
        s['reasons'] = dict(Counter(v.get('gate',{}).get('reason',v.get('action','invalid')) for v in logs))
        a,b = [[r['trials'][j]['result'] for r in group] for group in (refs,rows)]
        s['vs_release'] = paired(*[np.array([[r['rmse']] for r in group]) for group in (a,b)])
        s['more_lost'] = sum(y['lost']>x['lost'] for x,y in zip(a,b))
        s['less_lost'] = sum(y['lost']<x['lost'] for x,y in zip(a,b))
    save(OUT/'summary.json',summary)


def main():
    REF.mkdir(exist_ok=True)
    split,rows,params = map(table,(SPLIT_CSV,DEFAULT_SETS_CSV,PARAMS))
    names = sorted(k for k,v in split.items() if v['split']=='val')
    assert len(names)==428
    order = np.random.default_rng(801).permutation(names)
    frozen = read(ROOT/'E008/release_val1/manifest.json')
    assert digest(SPLIT_CSV)==frozen['split'] and digest(PARAMS)==frozen['params']
    sources = {p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
    sources.update({p.name:digest(p) for p in map(Path,['bitedata/refine.py','bitedata/sampling.py','meditmesh/reader.py'])})
    for ref in (frozen,read(ROOT/'E009/retain1/manifest.json')):
        assert all(sources[k]==v for k,v in ref['code'].items())
    seen = set(map(tuple,frozen['inputs']))
    for tag in ('surface1','train100','train500','remaining'):
        seen.update(map(tuple,read(ROOT/'E003'/tag/'manifest.json')['inputs']))
    jobs = []
    for i in INDICES:
        if stop() or not available():
            raise SystemExit(75 if stop() else 76)
        k = order[i]
        paths = [Path(DEFAULT_DATA_ROOT)/k/rows[k][j+'_file'] for j in ('upper','lower')]
        hashes = [digest(p) for p in paths]
        assert tuple(hashes) not in seen
        seen.add(tuple(hashes))
        jobs.append((REF,i,paths,hashes,frame(params[k]),None))
    cfg = dict(code=sources,split=digest(SPLIT_CSV),sets=digest(DEFAULT_SETS_CSV),params=digest(PARAMS),
               inputs=[j[3] for j in jobs],indices=list(INDICES),levels=list(LEVELS),seed=802,workers=4)
    meta = OUT/'manifest.json'
    if meta.exists():
        assert read(meta)==cfg
    else:
        save(meta,cfg)
    print(datetime.now(),os.getpid(),digest(meta),flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for n,ok in enumerate(pool.map(execute,jobs),1):
            if not ok:
                raise SystemExit(75 if stop() else 76)
            save(OUT/'progress.json',dict(completed=n,n=len(jobs)))
            print(datetime.now(),n,'/',len(jobs),flush=True)
    report()
    save(OUT/'done.json',dict(n=len(jobs),finished=str(datetime.now()),manifest=digest(meta)))


if __name__=='__main__':
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
