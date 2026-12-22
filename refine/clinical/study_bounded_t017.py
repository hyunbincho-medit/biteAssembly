"""E079. Train-only paired counterfactual, no changes to E067 outputs."""
from collections import Counter
from datetime import datetime
import fcntl
import os
from pathlib import Path
import numpy as np
from bitedata.refine import apply
from . import study_reverse_t017 as prev, check_reverse_stage_t017 as audit
from .study_reverse_t017 import (base,LEVELS,ACTIONS,read,save,sealed,finish,digest,
                                 require_resources,screen)
from .guarded_relief_t017 import assess

OUT = base.ROOT/'E079/bounded1'


def active():
    for tag in read(prev.OUT/'manifest.json')['tags']:
        for path in sorted((prev.OUT/tag).glob('[0-9]*.json')):
            require_resources()
            if any(v['candidate']['deep']==1 for v in read(path)['report'].values()):
                return True
    return False


def config():
    require_resources()
    cfg = prev.config()
    m = digest(prev.OUT/'manifest.json')
    h, marks = audit.completed(prev.OUT,cfg,m)
    code = dict(cfg['code'])
    for name in ('check_reverse_stage','relieve','contact_relief','guarded_relief','study_bounded'):
        key = name+'_t017'
        code[key] = digest(Path(__file__).with_name(key+'.py'))
    return dict(cfg, source=m,upstream=cfg['source'],summary=h,marks=marks,code=code,
                arms=['E067','bounded'],max_drift=.4,retain=.6,valid_fraction=.95)


def process(i,pair,hashes,row,decisions,signals):
    report, pending = {}, {}
    data = None
    for key,d,t in zip(LEVELS,decisions,row['keep'],strict=True):
        require_resources()
        assert (d is not None)==(t['info']['action']=='keep')
        assert (key in signals)==bool(d and d['info']['action'] in ACTIONS)
        original = d['result'] if d else t['result']
        record = dict(before=original,after=original,action='unchanged')
        report[key] = record
        if key not in signals:
            continue
        prior = signals[key]['candidate']
        if prior['deep']!=1:
            record['action'] = 'multiple' if prior['deep'] else 'no_single'
            continue
        if data is None:
            assert [digest(p) for p in pair]==hashes
            data = base.load(pair,i)
            mesh = base.Measure(data,i)
        q = np.asarray(original['pose'])
        assert screen(*data[0],q,require_resources)==prior
        picked,action = assess(mesh,*data[0],q,require_resources)
        assert action in ('review','sparse','contact','twist')
        assert bool(picked)==(action in ('contact','twist'))
        record['action'] = action
        if picked:
            pending[key] = picked['selected']
    # Freeze all arms before using recorded occlusion.
    if pending:
        u,v = data[3]
        gt = np.linalg.solve(v,u)
        truth = apply(gt,data[1][0])
        contact = mesh.evaluate(gt)[1]
        for key,p in pending.items():
            require_resources()
            rev = screen(*data[0],p,require_resources)
            assert rev['valid'] and not rev['deep'] and not rev['oblique']
            old = report[key]['before']
            ref = base.metrics(mesh,np.asarray(old['pose']),truth,contact,None,v)
            assert abs(ref['rmse']-old['rmse'])<1e-8 and ref['lost']==old['lost']
            report[key]['after'] = base.metrics(mesh,p,truth,contact,None,v)
            report[key]['reverse'] = rev
    return report


def paired(rows):
    a,b = [np.array([r[k]['rmse'] for r in rows]) for k in ('before','after')]
    assert np.isfinite(a).all() and np.isfinite(b).all()
    def stats(x):
        return dict(mean=float(x.mean()),median=float(np.median(x)),p95=float(np.percentile(x,95)),
                    tail=int((x>5).sum())) if len(x) else None
    def worse(test):
        return sum(bool(test(r['before'],r['after'])) for r in rows)
    return dict(n=len(rows),before=stats(a),after=stats(b),worse=int((b>a+1.e-8).sum()),
                new5=int(((a<=5)&(b>5)).sum()),ge05=int((b-a>=.5).sum()),
                loss_up=worse(lambda x,y:y['lost']>x['lost']),
                lost_contact=worse(lambda x,y:x['stats']['contact_mm2']>0 and y['stats']['contact_mm2']==0),
                depth_up=worse(lambda x,y:y['stats']['depth_mm']>x['stats']['depth_mm']))


def summarize(rows,flags):
    assert len(rows)==len(flags) and all(f in (True,False) for f in flags)
    result = {}
    for group,f in [('all',None),('gap_le05',False),('gap_gt05',True)]:
        result[group] = {}
        for k in LEVELS:
            a = [r[k] for r,g in zip(rows,flags) if f is None or g==f]
            b = [r for r in a if r['action'] in ('twist','contact')]
            result[group][k] = dict(actions=dict(Counter(r['action'] for r in a)),
                                    full=paired(a),proposed=paired(b))
    return result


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
    roots = (base.prev.SOURCE,base.prev.OUT,base.OUT,prev.prev.OUT,prev.OUT)
    for i,pair in zip(range(lo,lo+1200),base.selected(lo,lo+1200),strict=True):
        require_resources()
        name = f'{i:04}.json'
        paths = [root/tag/name for root in roots]
        a,b,c,z,w = map(read,paths)
        assert [v['source'] for v in (b,c,z,w)]==[digest(p) for p in paths[:-1]]
        row = base.assemble(a,b['records'],c['decisions'])
        report = process(i,pair,cfg['inputs'][i-500],row,z['decisions'],w['report'])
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
        actions = summary['all'][k]['actions']
        assert 1200-actions.get('unchanged',0)==ref['all'][k]['n']
        assert sum(actions.get(a,0) for a in ('multiple','review','sparse','twist','contact'))==ref['all'][k]['candidate']['flagged']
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
