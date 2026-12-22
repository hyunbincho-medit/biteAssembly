"""E017 train-only preregistered replay and replication on two sealed blocks."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
from .dense_t017 import accept
from .study_relax_t017 import BASE as RELAX, freeze, process, summarize, advance, PRIOR
from .pilot import ROOT,save,digest,table
from .study_motion import require_resources,read,completed
from .relations import PARAMS, LEVELS
from .batch import selected

OUT = ROOT/'E017/dense1'
STAGES = [('screen',500,1700),('fresh1',1700,2100),('fresh2',2100,2500)]
HASHES = ['28f84dcfd39c7b67a459e460b4c92881ea10e34a04418ba42663f9a5a2cd78b9',
          '616afce11d0df6c9e27b6abdc90567b8398c2df1ed8527ad5f915174eb639297',
          '7954959dde6af94a47b869491cc6d860b03109a71ce4d25d4e5d33ed27ad457f']


def config():
    cfg = freeze('screen1')
    old = RELAX/'screen1'
    assert completed(old,1200)==cfg
    assert digest(old/'manifest.json')=='3d7d6cd154eb172b1babeac86b16224e338ce86cd9ac55c51d0dbacfc1a5f917'
    assert read(old/'done.json')['summary']==digest(old/'summary.json')=='12795882089aaf013a8ed1545cc31bef0bb04801c6ece55bafbe86342247782b'
    for (tag,start,end),h in zip(STAGES,HASHES,strict=True):
        p = PRIOR/tag
        done = read(p/'done.json')
        assert done['manifest']==cfg['source'] and done['n']==end-start
        assert done['summary']==digest(p/'summary.json')==h
    code = {k:digest(Path(__file__).with_name(k)) for k in ('dense_t017.py','study_dense_t017.py')}
    inputs = read(PRIOR/'manifest.json')['inputs'][:2000]
    assert len(set(map(tuple,inputs)))==len(inputs)==2000
    return dict(code=code,previous=cfg['code'],split=cfg['split'],source=cfg['source'],
                inputs=inputs,seed=802,threshold=100,hashes=HASHES,workers=1)


def transform(row, screen):
    for c,t,level in zip(row['controls'],row['trials'],LEVELS,strict=True):
        require_resources()
        assert t['level']==level==c['level']
        info = t['info']
        start = time.monotonic()
        ok = accept(info['action'],t['result']['stats']['contact_mm2'])
        if not ok:
            if info['action']=='relax':
                t['info'] = dict(info,action='density')
            else:
                assert t['result']==t['previous']
            t['result'] = t['previous']
        t['seconds'] = time.monotonic()-start + (0 if screen else t['seconds'])
    return row


def report(rows):
    s = summarize(rows)
    for v in s.values():
        v['dense'] = v.pop('recapture')
    return s


def finish(path,meta,summary,n,passed):
    require_resources()
    save(path/'summary.json',summary)
    save(path/'done.json',dict(n=n,manifest=meta,summary=digest(path/'summary.json'),passed=passed))


def run():
    cfg = config()
    path = OUT/'manifest.json'
    assert not path.exists()
    save(path,cfg)
    meta = digest(path)
    print(datetime.now(),os.getpid(),meta,flush=True)
    params = table(PARAMS)
    final = {}
    fresh = []
    for tag,start,end in STAGES:
        assert cfg==config() and digest(path)==meta
        folder = OUT/tag
        folder.mkdir()
        screen = tag=='screen'
        pairs = selected(start,end)
        print(datetime.now(),tag,'start',flush=True)
        for i,pair in zip(range(start,end),pairs,strict=True):
            require_resources()
            name = f'{i:04}.json'
            if screen:
                row = read(RELAX/'screen1'/name)
                ref = read(PRIOR/tag/name)
                assert row['controls']==ref['controls']
                assert all(x['previous']==y['result'] for x,y in zip(row['trials'],ref['trials'],strict=True))
            else:
                row = process(i,pair,cfg['inputs'][i-500],params)
            save(folder/name,transform(row,screen))
            n = i+1-start
            save(OUT/'progress.json',dict(stage=tag,completed=i-499,n=2000,within=n))
            if n==1 or n%50==0:
                print(datetime.now(),tag,n,flush=True)
        rows = [read(folder/f'{i:04}.json') for i in range(start,end)]
        s = report(rows)
        ref = read(PRIOR/tag/'summary.json')
        for k,v in s.items():
            assert v['vs_anchor']['before']==ref[k]['vs_initial']['after']
        ok = advance(s)
        finish(folder,meta,s,len(rows),ok)
        final[tag] = s
        print(datetime.now(),tag,ok,digest(folder/'summary.json'),flush=True)
        if screen and not ok:
            break
        if not screen:
            fresh.extend(rows)
    if fresh:
        assert len(fresh)==800
        final['replication'] = report(fresh)
        ok = advance(final['replication'])
    assert cfg==config() and digest(path)==meta
    finish(OUT,meta,final,end-500,ok)
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
