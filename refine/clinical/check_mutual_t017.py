"""E038. Verify saved arms, replay all active choices and pair failures by set."""
from collections import Counter
import math
import sys
import numpy as np
from bitedata.refine import apply
from .check_route_t017 import flags_for,describe
from .check_strata_t017 import sealed
from .check_trials_t017 import angle
from .motion_guard import rigid
from .study_mutual_t017 import (OUT, PRIOR, ARMS, read, digest, config, require_resources,
                                selected, arm_rows, load, Measure, rms, propose)


def check_action(c,z,t):
    assert z['retain']==t['retain'] and z['anchor']==t['anchor'] and z['result']==t['previous']
    a,b = c['initial']['stats'],z['anchor']['stats']
    gate = (.5<=a['depth_mm']<1.5 and 0<=a['contact_mm2']<=20 and a['suspected_mm2']>0
            and b['valid']>=100 and 0<=b['contact_mm2']<50)
    active = gate and z['info']['action']!='moderate'
    if active:
        assert z['info']['action'] in ('rejected','tie','ambiguous')
        assert z['anchor']==z['result']==z['previous']
    info = t['info']
    action = info['action']
    assert active==(action!='unchanged')
    assert math.isfinite(t['seconds']) and t['seconds']>=0
    if action in ('ranked','conflict','rejected'):
        assert 0<=info['accepted']<=info['tries']<=3 and info['tries']>=1
        assert (action=='rejected')==(info['accepted']==0)
        if action=='conflict':
            assert info['accepted']>=2
    if action=='ranked':
        v = t['result']['stats']
        assert v['valid']>=b['valid'] and v['contact_mm2']>=100
        assert v['suspected_mm2']==v['depth_mm']==0
        assert angle(c['initial']['pose'],t['result']['pose'])<=12.0001
    else:
        assert action in ('unchanged','ambiguous','conflict','rejected') and t['result']==z['result']
    return active


def replay(i,pair,hashes,c,arms):
    assert [digest(p) for p in pair]==hashes
    data = load(pair,i)
    mesh = Measure(data,i)
    _,(up,low),(_,ln),(u,v) = data
    start,prior = np.array(c['initial']['pose']),np.array(arms[0]['previous']['pose'])
    assert mesh.evaluate(start)[0]==c['initial']['stats']
    assert mesh.evaluate(prior)[0]==arms[0]['previous']['stats']
    for mutual,t in zip((True,False),arms,strict=True):
        pose,info = propose(mesh,low,ln,start,prior,require_resources,mutual=mutual)
        assert info==t['info'] and rigid(pose)
        np.testing.assert_allclose(pose,t['result']['pose'],atol=1e-9,rtol=0)
    gt = np.linalg.solve(v,u)
    truth = apply(gt,up)
    gtmask = mesh.evaluate(gt)[1]
    for t in arms:
        result = t['result']
        pose = np.array(result['pose'])
        assert abs(rms(apply(pose,up),truth)-result['rmse'])<1e-8
        stats,mask,_ = mesh.evaluate(pose)
        assert stats==result['stats'] and int((gtmask & ~mask).sum())==result['lost']
        if t['info']['action']=='ranked':
            assert rms(apply(start,up),apply(pose,up))<=6+1e-9 and mask.sum()>=18


def verify_stage(folder,prior,cfg,meta,tag,lo):
    require_resources()
    assert __debug__ and cfg==read(folder/'manifest.json') and digest(folder/'manifest.json')==meta
    assert lo==dict(screen=500,repeat=1700)[tag]
    if tag=='repeat':
        sealed(folder/'screen',1200,meta)
        assert read(folder/'screen/done.json')['passed'] is True
    d = folder/tag
    h = sealed(d,1200,meta)
    assert len(list(d.glob('[0-9]*.json')))==1200
    s = read(d/'summary.json')
    pairs = selected(lo,lo+1200)
    rows = []
    groups = Counter()
    for i in range(lo,lo+1200):
        require_resources()
        ref,r = [read(root/tag/f'{i:04}.json') for root in (prior,folder)]
        assert ref['controls']==r['controls']
        for k,c,z,x,y in zip((0,4,6),r['controls'],ref['trials'],r['mutual'],r['one_way'],strict=True):
            assert c['level']==z['level']==x['level']==y['level']==k
            active = check_action(c,z,x)
            assert check_action(c,z,y)==active
            if active:
                replay(i,pairs[i-lo],cfg['inputs'][i-500],c,[x,y])
                tail = tuple(round(q['rmse'],10)>5 for q in (z['result'],x['result'],y['result']))
                groups[k,tail] += 1
        rows.append(r)
    flags = flags_for(arm_rows(rows,'mutual'),lo)
    passed = True
    for arm in ARMS:
        print(tag,arm,flush=True)
        part = arm_rows(rows,arm)
        describe(part,s[arm],flags)
        for j,k in enumerate(('L0','L4','L6')):
            delta = [round(t['result']['rmse'],10)-round(t['previous']['rmse'],10)
                     for r in part for t in [r['trials'][j]]]
            ci = np.percentile(np.random.default_rng(17).choice(delta,(2000,1200)).mean(1),[2.5,97.5])
            q = s[arm][k]['vs_anchor']
            assert np.allclose(ci,q['mean_ci'],atol=1e-12,rtol=0)
            if arm=='mutual':
                passed &= q['new5']==0 and q['ge05']==0
                if k=='L6':
                    passed &= (q['rescued5']>0 and q['after']['mean']<q['before']['mean']
                               and q['loss_up']<=q['loss_down'])
                else:
                    passed &= q['after']['mean']<=q['before']['mean']+.001
    assert read(d/'done.json')['passed'] is bool(passed)
    assert sealed(d,1200,meta)==h
    print(tag,h,passed,'active tail E022/mutual/one_way',dict(groups),flush=True)
    if (folder/'exit').exists():
        assert (folder/'exit').read_text().strip()=='0'
        sealed(folder,read(folder/'progress.json')['completed'],meta)
        assert read(folder/'summary.json')[tag]==s
    return groups


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    meta,tag = sys.argv[1:]
    verify_stage(OUT,PRIOR,config(),meta,tag,dict(screen=500,repeat=1700)[tag])
