"""E074. Paired reverse-depth audit of sealed E067 acceptances, no pose selection."""
from datetime import datetime
from pathlib import Path
import fcntl
import os
import numpy as np
from . import study_region_keep_t017 as prev, check_region_stage_t017 as audit
from .study_region_keep_t017 import base,require_resources,read,save,digest,sealed,finish
from .aligned_depth_t017 import screen

OUT = base.ROOT/'E074/reverse1'
ACTIONS = ('regions','consensus')
ARMS = ('candidate','old','prior')
LEVELS = ('L0','L4','L6')


def active():
    return any(s['actions'].get(k,0) for s in read(prev.OUT/'screen/summary.json').values()
               for k in ACTIONS)


def config():
    require_resources()
    cfg = prev.config()
    m = digest(prev.OUT/'manifest.json')
    tags,h,marks = audit.completed(prev.OUT,cfg,m)
    code = dict(cfg['code'])
    for name in ('check_region_stage_t017','reverse_depth_t017','aligned_depth_t017','study_reverse_t017'):
        code[name] = digest(Path(__file__).with_name(name+'.py'))
    return dict(cfg,source=m,upstream=cfg['source'],tags=tags,summary=h,marks=marks,
                arms=list(ARMS),code=code,threshold_mm=.5,angle_deg=45)


def process(i,pair,hashes,row,decisions):
    require_resources()
    output = {}
    meshes = None
    for k,t,z in zip(LEVELS,row['keep'],decisions,strict=True):
        assert (z is not None)==(t['info']['action']=='keep')
        if not z or z['info']['action'] not in ACTIONS:
            continue
        if meshes is None:
            assert [digest(p) for p in pair]==hashes
            meshes = base.load(pair,i)[0]
        records = (z['result'],t['result'],t['previous'])
        output[k] = {arm:screen(*meshes,np.asarray(r['pose']),require_resources)
                     for arm,r in zip(ARMS,records,strict=True)}
    return output


def summarize(rows,flags):
    assert len(rows)==len(flags)
    reports = {}
    for group,flag in [('all',None),('gap_le05',False),('gap_gt05',True)]:
        sets = [r for r,f in zip(rows,flags) if flag is None or f==flag]
        totals = dict(sets=len(sets),changed=sum(bool(r) for r in sets))
        for k in LEVELS:
            pairs = [r[k] for r in sets if k in r]
            result = dict(n=len(pairs))
            for arm in ARMS:
                z = [p[arm] for p in pairs]
                for r in z:
                    assert min(r['deep'],r['oblique'])>=0 and r['deep']+r['oblique']<=r['valid'] and 0<=r['depth']<=2.000001
                    assert (r['depth']>.5)==bool(r['deep'])
                result[arm] = dict(flagged=sum(t['deep']>0 for t in z),
                                   oblique=sum(t['oblique']>0 for t in z),
                                   unknown=sum(t['valid']==0 for t in z),
                                   maximum=max((r['depth'] for r in z),default=None))
                if arm!='candidate':
                    valid = [p for p in pairs if all(p[k]['valid'] and (p[k]['deep'] or not p[k]['oblique'])
                                                     for k in (arm,'candidate'))]
                    result[arm].update(paired=len(valid),
                        new=sum(p['candidate']['deep']>0 and p[arm]['deep']==0 for p in valid),
                        cleared=sum(p['candidate']['deep']==0 and p[arm]['deep']>0 for p in valid))
            totals[k] = result
        reports[group] = totals
    return reports


def stage(out,cfg,m,tag,lo,write):
    require_resources()
    assert cfg==read(out/'manifest.json') and digest(out/'manifest.json')==m
    assert tag in cfg['tags'] and lo==dict(screen=500,repeat=1700)[tag]
    d = out/tag
    if tag=='repeat':
        sealed(out/'screen',1200,m)
        assert read(out/'screen/done.json')['passed'] is True
    if write:
        d.mkdir()
    else:
        sealed(d,1200,m)
        assert len(list(d.glob('[0-9]*.json')))==1200
    records,labels = [],[]
    roots = (base.prev.SOURCE,base.prev.OUT,base.OUT,prev.OUT)
    for i,pair in zip(range(lo,lo+1200),base.selected(lo,lo+1200),strict=True):
        require_resources()
        name = f'{i:04}.json'
        paths = [root/tag/name for root in roots]
        a,b,c,z = map(read,paths)
        assert [v['source'] for v in (b,c,z)]==[digest(p) for p in paths[:-1]]
        row = base.assemble(a,b['records'],c['decisions'])
        report = process(i,pair,cfg['inputs'][i-500],row,z['decisions'])
        require_resources()
        data = dict(source=digest(paths[-1]),report=report)
        if write:
            assert not (d/name).exists()
            save(d/name,data)
            n = i-lo+1
            save(out/'progress.json',dict(stage=tag,within=n,n=len(cfg['tags'])*1200,completed=i-499))
            if n==1 or n%25==0:
                print(datetime.now(),tag,n,flush=True)
        else:
            assert read(d/name)==data
        records.append(report)
        labels.append(dict(trials=row['keep']))
    summary = summarize(records,base.flags_for(labels,lo))
    ref = read(prev.OUT/tag/'summary.json')
    for k in LEVELS:
        assert summary['all'][k]['n']==sum(ref[k]['actions'].get(a,0) for a in ACTIONS)
    if write:
        finish(d,m,1200,summary,True)
    else:
        assert summary==read(d/'summary.json') and read(d/'done.json')['passed'] is True
    return summary


def run():
    audit.check()
    cfg = config()
    assert active() and not (OUT/'manifest.json').exists()
    save(OUT/'manifest.json',cfg)
    m = digest(OUT/'manifest.json')
    print(datetime.now(),os.getpid(),m,flush=True)
    results = {}
    for tag in cfg['tags']:
        lo = dict(screen=500,repeat=1700)[tag]
        assert cfg==config()
        results[tag] = stage(OUT,cfg,m,tag,lo,True)
        assert results[tag]==stage(OUT,cfg,m,tag,lo,False)
    assert cfg==config()
    finish(OUT,m,len(results)*1200,results,True)
    print(datetime.now(),'complete',cfg['tags'][-1],True,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    require_resources()
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
