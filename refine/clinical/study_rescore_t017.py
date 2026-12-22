"""E045. Compare E041, rigid veto and replacement on sealed train stages."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
import numpy as np
from bitedata.refine import apply
from . import study_replicate_t017 as prev
from .check_replicate_stage_t017 import completed, check as check_source
from .study_mutual_t017 import (ROOT, selected, require_resources, digest, read, save,
    arm_rows, report, load, Measure, table, frame, PARAMS, metrics, finish, STAGES)
from .check_route_t017 import flags_for, describe
from .check_strata_t017 import sealed
from .rescore_t017 import predict
from .replay import paired

OUT = ROOT/'E045/rescore1'
ARMS = ('base','rigid','keep')


def config():
    require_resources()
    cfg = prev.config()
    meta = digest(prev.OUT/'manifest.json')
    tags,h,marks = completed(prev.OUT,cfg,meta)
    code = dict(cfg['code'])
    for name in ('phase_t017','rigid_vote_t017','replace_t017','rescore_t017',
                 'check_replicate_stage_t017','study_rescore_t017'):
        code[name] = digest(Path(__file__).with_name(name+'.py'))
    return dict(cfg,source=meta,upstream=cfg['source'],tags=tags,summary=h,marks=marks,
                arms=list(ARMS),code=code,workers=1)


def active():
    return any(x['actions'].get('ranked',0)>0 for x in read(prev.OUT/'screen/summary.json')['keep'].values())


def process(i,pair,hashes,plane,source,records):
    require_resources()
    if not any(r and r['vote']['keep'] for r in records):
        return [None]*3
    assert [digest(p) for p in pair]==hashes
    data = load(pair,i)
    mesh = Measure(data,i)
    decisions = []
    for c,t,r in zip(source['controls'],source['mutual'],records,strict=True):
        if not r or not r['vote']['keep']:
            decisions.append(None)
            continue
        assert t['info']['action']=='ranked' and r['vote']['reason']=='keep'
        tick = time.monotonic()
        p,info = predict(mesh,np.asarray(c['initial']['pose']),*data[0],i,
                         np.asarray(t['previous']['pose']),np.asarray(t['result']['pose']),
                         require_resources)
        assert info['n']==r['vote']['n']
        decisions.append(dict(pose=p.tolist(),info=info,seconds=time.monotonic()-tick))
    # Reference transforms and contact labels are accessed after all decisions.
    u,v = data[3]
    gt = np.linalg.solve(v,u)
    truth = apply(gt,data[1][0])
    contact = mesh.evaluate(gt)[1]
    for z,t in zip(decisions,source['mutual'],strict=True):
        if z is None:
            continue
        p = np.asarray(z.pop('pose'))
        z['result'] = metrics(mesh,p,truth,contact,plane,v)
        action = z['info']['action']
        assert action in ('keep','rollback','replace')
        if action!='replace':
            ref = t['result' if action=='keep' else 'previous']
            np.testing.assert_allclose(p,ref['pose'],rtol=0,atol=1.e-10)
            assert abs(z['result']['rmse']-ref['rmse'])<1.e-8
            z['result'] = ref
    return decisions


def assemble(source,records,decisions):
    ref = prev.assemble(source,records)
    out = dict(controls=source['controls'],base=[],rigid=[],keep=[])
    for t,z in zip(ref['keep'],decisions,strict=True):
        assert (z is not None)==(t['info']['action']=='ranked')
        out['base'].append(dict(t,seconds=0.))
        if z is None:
            for arm in ('rigid','keep'):
                out[arm].append(dict(t,seconds=0.))
            continue
        assert np.isfinite(z['seconds']) and z['seconds']>=0
        for arm in ('rigid','keep'):
            action = z['info']['action']
            if arm=='rigid' and action=='replace':
                action = 'rollback'
            result = t['previous'] if action=='rollback' else z['result']
            out[arm].append(dict(t,result=result,info=dict(action=action),seconds=z['seconds']))
    return out


def scores(rows):
    summaries = {a:report(arm_rows(rows,a)) for a in ARMS}
    for a in ARMS:
        for j,k in enumerate(('L0','L4','L6')):
            ts = [r[a][j] for r in rows]
            s = summaries[a][k]
            s['pen_up'] = sum(t['result']['stats']['suspected_mm2']>t['previous']['stats']['suspected_mm2']
                              for t in ts)
            x,y,b = (np.array([[r[arm][j][f]['rmse']] for r in rows]) for arm,f in
                     (('base','result'),(a,'result'),('base','previous')))
            s['vs_base'] = paired(x,y)
            s['rescue_lost'] = int(((b.round(10)>5)&(x.round(10)<=5)&(y.round(10)>5)).sum())
    return summaries


def passed(summary):
    if not prev.passed(summary):
        return False
    for k,s in summary['keep'].items():
        q = s['vs_base']
        delta = q['after']['mean']-q['before']['mean']
        if q['new5'] or q['ge05'] or s['rescue_lost'] or not delta<=.001:
            return False
        if k=='L6' and delta>=0:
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
    rows = []
    params = table(PARAMS)
    for i,pair in zip(range(lo,lo+1200),selected(lo,lo+1200),strict=True):
        require_resources()
        name = f'{i:04}.json'
        path,up = prev.OUT/tag/name,prev.SOURCE/tag/name
        r,source = read(path),read(up)
        assert r['source']==digest(up)
        plane = frame(params[pair[0].parent.name])
        result = process(i,pair,cfg['inputs'][i-500],plane,source,r['records'])
        require_resources()
        if write:
            assert not (d/name).exists()
            save(d/name,dict(source=digest(path),decisions=result))
            n = i-lo+1
            save(out/'progress.json',dict(stage=tag,within=n,n=len(cfg['tags'])*1200,completed=i-499))
            if n==1 or n%25==0:
                print(datetime.now(),tag,n,flush=True)
        else:
            z = read(d/name)
            assert z['source']==digest(path)
            for a,b in zip(z['decisions'],result,strict=True):
                if b is None:
                    assert a is None
                else:
                    assert a==dict(b,seconds=a['seconds'])
            result = z['decisions']
        rows.append(assemble(source,r['records'],result))
    summary = scores(rows)
    ok = passed(summary)
    for k,v in summary['base'].items():
        assert v['vs_anchor']==read(prev.OUT/tag/'summary.json')['keep'][k]['vs_anchor']
    if write:
        finish(d,meta,1200,summary,ok)
    else:
        assert summary==read(d/'summary.json') and read(d/'done.json')['passed'] is ok
        flags = flags_for(arm_rows(rows,'base'),lo)
        for arm in ARMS:
            print(tag,arm,flush=True)
            describe(arm_rows(rows,arm),summary[arm],flags)
        sealed(d,1200,meta)
    return summary


def run():
    check_source()
    cfg = config()
    assert active() and not (OUT/'manifest.json').exists()
    save(OUT/'manifest.json',cfg)
    meta = digest(OUT/'manifest.json')
    print(datetime.now(),os.getpid(),meta,flush=True)
    stages = {}
    for tag,lo,_ in STAGES:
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
