"""E030. Paired replay, with quality labels joined after all choices are saved."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
import numpy as np
from .study_transfer_t017 import (ROOT, SOURCE, META, config as upstream, read, digest,
                                  require_resources, score, save, finish, sealed, completed)
from .sparse_release_t017 import prefer_base

OUT = ROOT/'E030/sparse1'
STAGES = (('screen',500),('repeat',1700))
QUALITY = {
    'screen': ('quality2','19252f0cf7827d874ce6718d6e800b754c601810b42e678380023097e48a575a',
               'b3b884c71082c5a8e29f97d4d13b8bd9b55477fe068590aa377dc67aba9297d2'),
    'repeat': ('quality3','75a16e925e62bb239be5c5cdc9d2c671d1c68528ed7f59be60bde6a3fb20c1be',
               'd77d0da1e5d35f2a899c3a3a2da13372a7a24e07f44bbc36829a19853f7ccfa9')}


def config():
    upstream()
    assert sealed(SOURCE/'repeat',1200,META)=='e9b2006e76eb91c9b7ae833f18b7f0954c0effab82158681a4ba0721420108a4'
    cfg = read(SOURCE/'manifest.json')
    for tag,lo in STAGES:
        name,h,s = QUALITY[tag]
        d = ROOT/'E014'/name
        assert digest(d/'manifest.json')==h and sealed(d,1200,h)==s
        q = completed(d,1200)
        assert q['inputs']==cfg['inputs'][lo-500:lo+700]
    files = ('sparse_release_t017','study_sparse_release_t017','study_transfer_t017',
             'replay','motion_guard','check_updates_t017')
    code = {f:digest(Path(__file__).with_name(f+'.py')) for f in files}
    return dict(source=META,split=cfg['split'],quality={k:list(v) for k,v in QUALITY.items()},
                code=code,seed=802,levels=[0,4,6],bootstrap=17)


def choose(row):
    decisions = {}
    for k,c,t in zip((0,4,6),row['controls'],row['trials'],strict=True):
        assert k==c['level']==t['level']
        a,b = c['initial'],c['baseline']
        poses = [np.asarray(v['pose']) for v in (a,b,t['retain'],t['result'])]
        decisions[f'L{k}'] = prefer_base(*poses,a['stats'],b['stats'])
    return decisions


def passed(s):
    x,y,z = [s[k]['all']['anchor'] for k in ('L0','L4','L6')]
    return (all(v['new5']==v['ge05']==v['pen_up']==0 for v in (x,y,z))
            and all(v['after']['mean']-v['before']['mean']<=.0011 for v in (x,y))
            and y['loss_down']>=y['loss_up'] and z['loss_down']>=z['loss_up']
            and z['after']['mean']<z['before']['mean'] and z['rescued5']>=1)


def summarize(tag,lo):
    groups = {k:[] for k in ('L0','L4','L6')}
    labels = []
    for i in range(lo,lo+1200):
        require_resources()
        name = f'{i:04}.json'
        p = read(OUT/tag/name)
        row = read(SOURCE/tag/name)
        assert p['source']==digest(SOURCE/tag/name)
        q = read(ROOT/'E014'/QUALITY[tag][0]/name)
        assert q['floating']==(q['gap']>.5) and np.isfinite(q['gap'])
        labels.append(q['floating'])
        for k,c,t in zip(groups,row['controls'],row['trials'],strict=True):
            b = c['baseline']
            after = b if p['prefer_base'][k] else t['result']
            groups[k].append(dict(initial=c['initial'],baseline=b,anchor=t['result'],result=after))
    s = {}
    for k,g in groups.items():
        require_resources()
        s[k] = dict(all=score(g))
        for label,flag in (('le05',False),('gt05',True)):
            s[k][label] = score([t for t,f in zip(g,labels) if f==flag])
    return s


def run():
    cfg = config()
    m = OUT/'manifest.json'
    assert not m.exists()
    save(m,cfg)
    meta = digest(m)
    print(datetime.now(),os.getpid(),meta,flush=True)
    stages = {}
    for tag,lo in STAGES:
        assert config()==cfg and digest(m)==meta
        d = OUT/tag
        d.mkdir()
        for n in range(1,1201):
            require_resources()
            name = f'{lo+n-1:04}.json'
            path = SOURCE/tag/name
            h = digest(path)
            save(d/name,dict(source=h,prefer_base=choose(read(path))))
            if n==1 or n%20==0:
                save(OUT/'progress.json',dict(stage=tag,within=n,n=2400,completed=lo-500+n))
            if n==1 or n%200==0:
                print(datetime.now(),tag,n,flush=True)
        s = summarize(tag,lo)
        ok = passed(s)
        finish(d,meta,1200,s,ok)
        stages[tag] = s
        print(datetime.now(),tag,ok,digest(d/'summary.json'),flush=True)
        if not ok:
            break
    finish(OUT,meta,len(stages)*1200,stages,ok)
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
