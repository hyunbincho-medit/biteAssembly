"""E012. Evaluate a fixed initial-contact rule with independent train blocks."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
import numpy as np
from bitedata import SPLIT_CSV
from .batch import selected
from .gap import aggregate
from .pilot import ROOT, digest, save, table
from .relations import LEVELS, PARAMS, frame
from .replay import paired
from .study_motion import evaluate, read, require_resources, completed

OUT = ROOT/'E012/support1'
SRC = ROOT/'E010/motion400'
BLOCKS = ('pilot','block1','block2','block3')


def preserve(first, motion):
    return (motion>=1 and first.get('valid',0)>=100 and first['contact']>=18
            and first['spread1']>=6 and first['neg_rms']<=.006
            and first['neg05']==0 and .015<=first['p05']<=.5)


def process(job):
    directory, i, paths, hashes, plane = job
    require_resources()
    name = f'{i:04}.json'
    target = directory/name
    if target.exists():
        assert len(read(target)['trials'])==3
        return
    raw = SRC if paths is None else directory/'raw'
    if paths is not None:
        assert evaluate((raw,i,paths,hashes,plane))==i
    source = read(raw/name)
    refs = read(raw/'reference'/name)
    trials = []
    for j,t in enumerate(source['trials']):
        first = refs['trials'][j]['info'].get('first',{})
        assert t['level']==refs['trials'][j]['level']==LEVELS[j]
        initial = source['controls'][j]['initial']
        previous = (t['info']['fallback'] and first.get('valid',0)>=100
                    and first['neg_rms']<=.23)
        start = time.monotonic()
        fallback = preserve(first,t['info']['motion_mm'])
        elapsed = time.monotonic()-start
        trials.append(dict(level=t['level'],result=initial if fallback else t['retain'],
                           retain=t['retain'],adaptive=initial if previous else t['retain'],
                           info=dict(fallback=fallback),seconds=elapsed))
    save(target,dict(trials=trials,controls=source['controls']))


def report(rows):
    summary = aggregate([dict(trials=r['controls']) for r in rows],rows)
    for j,level in enumerate(LEVELS):
        group = [r['trials'][j] for r in rows]
        block = summary[f'L{level}']
        block['fallback'] = sum(t['info']['fallback'] for t in group)
        block['supported'] = block.pop('gap')
        block['selection_only'] = block.pop('timing')
        for key in ('retain','adaptive','baseline'):
            before = ([r['controls'][j]['baseline'] for r in rows] if key=='baseline'
                      else [t[key] for t in group])
            after = [t['result'] for t in group]
            score = paired(*[np.array([[x['rmse']] for x in g]) for g in (before,after)])
            delta = [b['lost']-a['lost'] for a,b in zip(before,after)]
            score['loss_up'] = sum(x>0 for x in delta)
            score['loss_down'] = sum(x<0 for x in delta)
            block['vs_'+key] = score
    return summary


def run():
    require_resources()
    archived = completed(SRC,400)
    assert digest(SRC/'summary.json')==read(SRC/'done.json')['summary']
    assert digest(SPLIT_CSV)==archived['split'] and digest(PARAMS)==archived['params']
    for k,v in archived['code'].items():
        assert digest(Path(k) if '/' in k else Path(__file__).with_name(k))==v
    prev = ROOT/'E011/adaptive400'
    assert (prev.parent/'exit').read_text().strip()=='0'
    assert digest(prev/'summary.json')==read(prev/'done.json')['summary']
    remaining = ROOT/'E003/remaining'
    assert digest(remaining/'manifest.json')==read(remaining/'done.json')['manifest']
    hashes = read(remaining/'manifest.json')['inputs'][:1200]
    assert len(set(map(tuple,hashes+archived['inputs'])))==1600
    cfg = dict(code=digest(Path(__file__)),source=digest(SRC/'manifest.json'),
               adaptive=digest(prev/'summary.json'),remaining=digest(remaining/'manifest.json'),
               hashes=hashes,split=archived['split'],params=archived['params'],workers=4,
               levels=list(LEVELS),seed=802,blocks=list(BLOCKS),indices=[500,1700])
    meta = OUT/'manifest.json'
    if meta.exists():
        assert read(meta)==cfg
    else:
        save(meta,cfg)
    print(datetime.now(),os.getpid(),digest(meta),flush=True)
    params = table(PARAMS)
    merged = []
    for b,tag in enumerate(BLOCKS):
        require_resources()
        start = 100+400*b
        indices = range(start,start+400)
        d = OUT/tag
        d.mkdir(exist_ok=True)
        if b==0:
            jobs = [(d,i,None,None,None) for i in indices]
        else:
            (d/'raw/reference').mkdir(parents=True,exist_ok=True)
            pairs = selected(start,start+400)
            jobs = [(d,i,p,hashes[i-500],frame(params[p[0].parent.name]))
                    for i,p in zip(indices,pairs,strict=True)]
        print(datetime.now(),tag,'started',flush=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            for n,_ in enumerate(pool.map(process,jobs),1):
                save(OUT/'progress.json',dict(stage=tag,completed=b*400+n,n=1600,within=n))
                if n%10==0 or n==1:
                    print(datetime.now(),tag,n,'/400',flush=True)
        require_resources()
        rows = [read(d/f'{i:04}.json') for i in indices]
        assert len(rows)==400
        summary = report(rows)
        save(d/'summary.json',summary)
        save(d/'done.json',dict(n=len(rows),manifest=digest(meta),summary=digest(d/'summary.json')))
        assert digest(d/'summary.json')==read(d/'done.json')['summary']
        assert digest(meta)==read(d/'done.json')['manifest']
        if b==0:
            for j,k in enumerate(('L0','L4','L6')):
                assert summary[k]['vs_adaptive']['before']==read(prev/'summary.json')[k]['vs_initial']['after']
            before = sum(round(r['trials'][0]['retain']['rmse'],10)>=1 for r in rows)
            if not (summary['L0']['vs_initial']['ge1']<before and
                    summary['L6']['vs_initial']['after']['over5']<=summary['L6']['vs_adaptive']['before']['over5']):
                save(OUT/'rejected.json',dict(reason='pilot',n=400))
                print(datetime.now(),'pilot rejected',flush=True)
                raise SystemExit(78)
        else:
            merged.extend(rows)
    require_resources()
    assert len(merged)==1200
    save(OUT/'summary.json',report(merged))
    save(OUT/'done.json',dict(n=len(merged),pilot=400,finished=str(datetime.now()),
                               manifest=digest(meta),summary=digest(OUT/'summary.json')))


if __name__=='__main__':
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
