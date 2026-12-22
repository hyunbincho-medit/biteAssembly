"""E041. Recheck sealed E038 choices without generating or changing poses."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
import numpy as np
from bitedata.refine import apply
from .surface import Surface, topology
from .replicate_t017 import challenge, sample, StableFace
from . import study_mutual_t017 as base
from .study_mutual_t017 import (read, digest, save, require_resources, selected,
                                load, ROOT, report, finish, advance, arm_rows)
from .queue_normal_rank_t017 import completed_stages
from .check_route_t017 import flags_for, describe
from .check_strata_t017 import sealed

OUT = ROOT/'E041/replicate1'
SOURCE = base.OUT
ARMS = ('margin','keep')


def config():
    require_resources()
    meta = digest(SOURCE/'manifest.json')
    cfg = base.config()
    assert cfg==read(SOURCE/'manifest.json')
    tags = completed_stages(SOURCE,meta)
    code = dict(cfg['code'])
    for name in ('study_replicate_t017','replicate_t017','area_vote_t017','prior_vote_t017',
                 'stable_face_t017','center_surface_t017','queue_normal_rank_t017'):
        code[name] = digest(Path(__file__).with_name(name+'.py'))
    return dict(cfg,source=meta,tags=tags,workers=1,code=code,arms=list(ARMS),
                order='shared',sampling=[4105,8192,2048,512])


def decide(upper,lower,i,prior,pose):
    require_resources()
    tri,_,good,_ = topology(*upper)
    if not good.any():
        return dict(reason='no_surface',margin=False,keep=False,n=0)
    points,normals = sample(tri,good,[4105,i],8192)
    target = StableFace(Surface(*lower))
    near = np.zeros(len(points),bool)
    for p in (prior,pose):
        require_resources()
        near |= target.closest(apply(p,points))[0]<=2
    j = np.flatnonzero(near)[:2048]
    if len(j)<50:
        return dict(reason='sparse',margin=False,keep=False,n=len(j))
    vote = challenge(points[j],normals[j],target,pose,prior,require_resources)
    return dict(vote,n=len(j))


def process(i,pair,hashes,source):
    require_resources()
    if not any(t['info']['action']=='ranked' for t in source['mutual']):
        return [None]*3
    assert [digest(p) for p in pair]==hashes
    meshes = load(pair,i)[0]
    result = []
    for t in source['mutual']:
        if t['info']['action']!='ranked':
            result.append(None)
            continue
        tick = time.monotonic()
        vote = decide(*meshes,i,np.asarray(t['previous']['pose']),np.asarray(t['result']['pose']))
        result.append(dict(vote=vote,seconds=time.monotonic()-tick))
    return result


def assemble(src,records):
    out = dict(controls=src['controls'],margin=[],keep=[])
    for k,t,r in zip((0,4,6),src['mutual'],records,strict=True):
        assert t['level']==k and (r is not None)==(t['info']['action']=='ranked')
        if r:
            assert np.isfinite(r['seconds']) and r['seconds']>=0
        for arm in ARMS:
            use = r is not None and r['vote'][arm]
            action = 'unchanged' if not r else ('ranked' if use else 'rollback')
            out[arm].append(dict(t,info=dict(action=action),seconds=r['seconds'] if r else 0.,
                                 result=t['result'] if use else t['previous']))
    return out


def scores(rows):
    summaries = {a:report(arm_rows(rows,a)) for a in ARMS}
    for a in ARMS:
        for j,k in enumerate(('L0','L4','L6')):
            pairs = [(r[a][j]['previous'],r[a][j]['result']) for r in rows]
            summaries[a][k]['pen_up'] = sum(y['stats']['suspected_mm2']>x['stats']['suspected_mm2']
                                             for x,y in pairs)
    return summaries


def passed(summary):
    s = summary['keep']
    return bool(advance(s) and s['L6']['vs_anchor']['ge05']==0 and
                all(v['pen_up']==0 for v in s.values()))


def audit(out,cfg,meta,tag,lo):
    from collections import Counter
    require_resources()
    assert cfg==read(out/'manifest.json') and digest(out/'manifest.json')==meta
    assert tag in cfg['tags'] and lo==dict(screen=500,repeat=1700)[tag]
    if tag=='repeat':
        sealed(out/'screen',1200,meta)
        assert read(out/'screen/done.json')['passed'] is True
    d = out/tag
    h = sealed(d,1200,meta)
    assert len(list(d.glob('[0-9]*.json')))==1200
    rows,groups = [],Counter()
    for i,pair in zip(range(lo,lo+1200),selected(lo,lo+1200),strict=True):
        require_resources()
        name = f'{i:04}.json'
        path = SOURCE/tag/name
        src,z = read(path),read(d/name)
        assert z['source']==digest(path)
        r = z['records']
        replay = process(i,pair,cfg['inputs'][i-500],src)
        for k,t,x,y in zip((0,4,6),src['mutual'],r,replay,strict=True):
            if y is None:
                assert x is None
                continue
            v = x['vote']
            assert v==y['vote']
            if v['n']>=50:
                assert len(v['near'])+len(v['rivals'])<=3 and all(0<=a<2 for a in v['near'])
                assert v['safe']==(v['valid']>=50 and v['deep']==0 and v['contact']>=18)
                margin = v['safe'] and bool(v['rivals']) and all(
                    s<.98*v['polished'] for s in v['rivals'])
                assert v['margin']==margin and v['keep']==(margin and bool(v['near']))
            else:
                assert not v['margin'] and not v['keep']
            a,b = [round(t[j]['rmse'],10) for j in ('previous','result')]
            groups[k,v['reason'],a>5>=b,a<=5<b,b-a>=.5] += 1
        rows.append(assemble(src,r))
    s = read(d/'summary.json')
    assert s==scores(rows)
    flags = flags_for(arm_rows(rows,'keep'),lo)
    for a in ARMS:
        print(tag,a,flush=True)
        describe(arm_rows(rows,a),s[a],flags)
        for k in ('L0','L4','L6'):
            q = s[a][k]['vs_anchor']
            assert q['before']==read(SOURCE/tag/'summary.json')['mutual'][k]['vs_anchor']['before']
    assert read(d/'done.json')['passed'] is passed(s) and h==sealed(d,1200,meta)
    print(tag,h,'level/reason/rescue/new5/ge05 vs E022 before filtering',dict(groups),flush=True)


def run():
    from .check_mutual_t017 import verify_stage
    cfg = config()
    for tag in cfg['tags']:
        verify_stage(SOURCE,base.PRIOR,base.config(),cfg['source'],tag,dict(screen=500,repeat=1700)[tag])
    assert active_screen()
    manifest = OUT/'manifest.json'
    assert not manifest.exists()
    save(manifest,cfg)
    meta = digest(manifest)
    print(datetime.now(),os.getpid(),meta,flush=True)
    stages = {}
    for tag,lo,hi in base.STAGES:
        if tag not in cfg['tags']:
            break
        assert cfg==config() and digest(manifest)==meta
        d = OUT/tag
        d.mkdir()
        rows = []
        for i,pair in zip(range(lo,hi),selected(lo,hi),strict=True):
            require_resources()
            path = SOURCE/tag/f'{i:04}.json'
            src = read(path)
            r = process(i,pair,cfg['inputs'][i-500],src)
            require_resources()
            assert not (d/path.name).exists()
            save(d/path.name,dict(records=r,source=digest(path)))
            rows.append(assemble(src,r))
            n = len(rows)
            save(OUT/'progress.json',dict(n=1200*len(cfg['tags']),completed=i-499,stage=tag,within=n))
            if n==1 or n%25==0:
                print(datetime.now(),tag,n,flush=True)
        summary = scores(rows)
        ok = passed(summary)
        finish(d,meta,1200,summary,ok)
        audit(OUT,cfg,meta,tag,lo)
        stages[tag] = summary
        if not ok:
            break
    assert cfg==config()
    finish(OUT,meta,1200*len(stages),stages,ok)
    print(datetime.now(),'complete',list(stages)[-1],ok,flush=True)


def active_screen():
    summary = read(SOURCE/'screen/summary.json')['mutual']
    return any(s['actions'].get('ranked',0)>0 for s in summary.values())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    require_resources()
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
