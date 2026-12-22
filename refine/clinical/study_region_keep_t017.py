"""E067. E045-keep-only train comparison. One worker, no automatic launch."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
import numpy as np
from bitedata.refine import apply
from . import study_rescore_t017 as base, check_rescore_stage_t017 as audit
from .region_keep_t017 import predict
from .study_rescore_t017 import require_resources,read,save,digest,sealed,finish

OUT = base.ROOT/'E067/region1'


def config():
    require_resources()
    cfg = base.config()
    m = digest(base.OUT/'manifest.json')
    tags,h,marks = audit.completed(base.OUT,cfg,m)
    code = dict(cfg['code'])
    for name in ('check_rescore_stage','open_edge','rim','patch_rim','dual_rim','overlap',
                 'paired_veto','rim_rescue','spatial_rim','region_keep','study_region_keep'):
        key = name+'_t017'
        code[key] = digest(Path(__file__).with_name(key+'.py'))
    return dict(cfg,source=m,upstream=cfg['source'],tags=tags,summary=h,marks=marks,
                arms=['E045','region'],code=code,regional_seed=6401)


def process(i,pair,hashes,plane,row):
    require_resources()
    if not any(t['info']['action']=='keep' for t in row['keep']):
        return [None]*3
    assert [digest(p) for p in pair]==hashes
    data = base.load(pair,i)
    mesh = base.Measure(data,i)
    decisions = []
    for c,t in zip(row['controls'],row['keep'],strict=True):
        if t['info']['action']!='keep':
            decisions.append(None)
            continue
        tick = time.monotonic()
        p,info = predict(mesh,np.asarray(c['initial']['pose']),*data[0],i,
                         np.asarray(t['previous']['pose']),np.asarray(t['result']['pose']),
                         require_resources)
        decisions.append(dict(pose=p.tolist(),info=info,seconds=time.monotonic()-tick))
    u,v = data[3]
    gt = np.linalg.solve(v,u)
    truth = apply(gt,data[1][0])
    contact = mesh.evaluate(gt)[1]
    for t,d in zip(row['keep'],decisions,strict=True):
        if d is None:
            continue
        p = np.asarray(d.pop('pose'))
        d['result'] = base.metrics(mesh,p,truth,contact,plane,v)
        action = d['info']['action']
        assert action in ('keep','rollback','regions','consensus')
        if action in ('keep','rollback'):
            ref = t['result' if action=='keep' else 'previous']
            assert np.array_equal(p,ref['pose']) and abs(d['result']['rmse']-ref['rmse'])<1.e-8
            d['result'] = ref
    return decisions


def assemble(row,decisions):
    trials = []
    for t,d in zip(row['keep'],decisions,strict=True):
        assert (d is not None)==(t['info']['action']=='keep')
        z = dict(t,previous=t['result'],seconds=0.,info=dict(action='unchanged'))
        if d is not None:
            assert 0<=d['seconds']<np.inf
            z.update(d)
        trials.append(z)
    return dict(controls=row['controls'],trials=trials)


def scores(rows):
    summary = base.report(rows)
    for j,k in enumerate(('L0','L4','L6')):
        pairs = [(r['trials'][j]['previous']['stats'],r['trials'][j]['result']['stats']) for r in rows]
        summary[k]['pen_up'] = sum(any(b[t]>a[t] for t in ('depth_mm','suspected_mm2')) for a,b in pairs)
        summary[k]['lost_contact'] = sum(a['contact_mm2']>0 and b['contact_mm2']==0 for a,b in pairs)
    return summary


def passed(summary):
    for k in ('L0','L4','L6'):
        s = summary[k]
        p = s['vs_anchor']  # E045 is the paired reference in this study.
        delta = p['after']['mean']-p['before']['mean']
        if (s['pen_up'] or s['lost_contact'] or p['new5'] or p['ge05'] or
                p['loss_up']>p['loss_down'] or not delta<=.001):
            return False
        if k=='L6' and (delta>=0 or not p['rescued5']):
            return False
    return True


def stage(out,cfg,meta,tag,lo,write):
    require_resources()
    assert cfg==read(out/'manifest.json') and meta==digest(out/'manifest.json')
    assert tag in cfg['tags'] and lo==dict(screen=500,repeat=1700)[tag]
    if tag=='repeat':
        sealed(out/'screen',1200,meta)
        assert read(out/'screen/done.json')['passed'] and passed(read(out/'screen/summary.json'))
    d = out/tag
    if write:
        d.mkdir()
    else:
        sealed(d,1200,meta)
        assert len(list(d.glob('[0-9]*.json')))==1200
    params = base.table(base.PARAMS)
    rows = []
    for i,pair in zip(range(lo,lo+1200),base.selected(lo,lo+1200),strict=True):
        require_resources()
        name = f'{i:04}.json'
        a,b,c = [root/tag/name for root in (base.prev.SOURCE,base.prev.OUT,base.OUT)]
        z,y,x = read(a),read(b),read(c)
        assert y['source']==digest(a) and x['source']==digest(b)
        row = base.assemble(z,y['records'],x['decisions'])
        result = process(i,pair,cfg['inputs'][i-500],base.frame(params[pair[0].parent.name]),row)
        require_resources()
        if write:
            assert not (d/name).exists()
            save(d/name,dict(source=digest(c),decisions=result))
            n = i-lo+1
            save(out/'progress.json',dict(stage=tag,within=n,n=len(cfg['tags'])*1200,completed=i-499))
            if n==1 or n%25==0:
                print(datetime.now(),tag,n,flush=True)
        else:
            stored = read(d/name)
            assert stored['source']==digest(c)
            for new,old in zip(result,stored['decisions'],strict=True):
                if new is None:
                    assert old is None
                else:
                    assert old==dict(new,seconds=old['seconds'])
            result = stored['decisions']
        rows.append(assemble(row,result))
    summary = scores(rows)
    prev = read(base.OUT/tag/'summary.json')['keep']
    for k,v in summary.items():
        assert v['vs_anchor']['before']==prev[k]['vs_anchor']['after']
    ok = passed(summary)
    if write:
        finish(d,meta,1200,summary,ok)
    else:
        assert summary==read(d/'summary.json') and read(d/'done.json')['passed'] is ok
        base.describe(rows,summary,base.flags_for(rows,lo))
        sealed(d,1200,meta)
    return summary


def run():
    audit.check()
    cfg = config()
    assert any(s['actions'].get('keep',0) for s in read(base.OUT/'screen/summary.json')['keep'].values())
    path = OUT/'manifest.json'
    assert not path.exists()
    save(path,cfg)
    meta = digest(path)
    print(datetime.now(),os.getpid(),meta,flush=True)
    stages = {}
    for tag,lo,_ in base.STAGES:
        if tag not in cfg['tags']:
            break
        assert cfg==config()
        s = stage(OUT,cfg,meta,tag,lo,True)
        assert s==stage(OUT,cfg,meta,tag,lo,False)
        stages[tag] = s
        ok = passed(s)
        if not ok:
            break
    assert cfg==config()
    finish(OUT,meta,1200*len(stages),stages,ok)
    print(datetime.now(),'complete',list(stages)[-1],ok,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    require_resources()
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
