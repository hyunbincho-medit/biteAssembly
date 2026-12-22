"""E036. Recheck eligibility, actions, geometry, stage gates and rescue overlap."""
from collections import Counter
import sys
import numpy as np
from .check_trials_t017 import angle
from .check_residual_t017 import geometry, flags_for, describe, sealed
from .study_moderate_t017 import read, digest, require_resources, selected


def check_action(c,z,t):
    assert z['retain']==t['retain'] and z['anchor']==t['anchor'] and z['result']==t['previous']
    a,b = c['initial']['stats'],z['result']['stats']
    active = (z['anchor']['pose']==z['result']['pose'] and a['depth_mm']>=1.5
              and a['suspected_mm2']>=10 and b['valid']>=100 and 0<=b['contact_mm2']<50)
    info = t['info']
    action = info['action']
    assert active==(action!='unchanged')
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
    return action


def verify_stage(folder,prior,cfg,meta,tag,lo):
    require_resources()
    assert __debug__ and cfg==read(folder/'manifest.json') and digest(folder/'manifest.json')==meta
    assert lo==dict(screen=500,repeat=1700)[tag]
    if tag=='repeat':
        sealed(folder/'screen',1200,meta)
        assert read(folder/'screen/done.json')['passed']
    d = folder/tag
    h = sealed(d,1200,meta)
    assert len(list(d.glob('[0-9]*.json')))==1200
    s = read(d/'summary.json')
    pairs = selected(lo,lo+1200)
    rows = []
    failures = Counter()
    for i in range(lo,lo+1200):
        require_resources()
        ref,r = [read(root/tag/f'{i:04}.json') for root in (prior,folder)]
        assert ref['controls']==r['controls']
        for k,c,z,t in zip((0,4,6),r['controls'],ref['trials'],r['trials'],strict=True):
            assert c['level']==z['level']==t['level']==k
            action = check_action(c,z,t)
            if action=='ranked':
                geometry(i,pairs[i-lo],cfg['inputs'][i-500],c,t)
            if k==6 and action!='unchanged':
                failures[action,'entered'] += 1
                for key in ('previous','result'):
                    failures[action,key] += round(t[key]['rmse'],10)>5
        rows.append(r)
    describe(rows,s,flags_for(rows,lo))
    passed = True
    for j,k in enumerate(('L0','L4','L6')):
        delta = [round(t['result']['rmse'],10)-round(t['previous']['rmse'],10)
                 for r in rows for t in [r['trials'][j]]]
        ci = np.percentile(np.random.default_rng(17).choice(delta,(2000,1200)).mean(1),[2.5,97.5])
        q = s[k]['vs_anchor']
        assert np.allclose(ci,q['mean_ci'],atol=1e-12,rtol=0)
        passed &= q['new5']==0
        if k=='L6':
            passed &= (q['rescued5']>0 and q['ge1']==0 and q['after']['mean']<q['before']['mean']
                       and q['loss_up']<=q['loss_down'])
        else:
            passed &= q['ge05']==0 and q['after']['mean']<=q['before']['mean']+.001
    assert passed==read(d/'done.json')['passed']
    print(tag,h,passed,dict(failures),flush=True)
    if (folder/'exit').exists():
        assert (folder/'exit').read_text().strip()=='0'
        sealed(folder,read(folder/'progress.json')['completed'],meta)
        assert read(folder/'summary.json')[tag]==s
    return rows


def overlap(first,second):
    counts = Counter()
    for a,b in zip(first,second,strict=True):
        x,y = a['trials'][2],b['trials'][2]
        assert a['controls']==b['controls'] and x['previous']==y['previous'] and x['level']==y['level']==6
        old = round(x['previous']['rmse'],10)>5
        u,v = [round(t['result']['rmse'],10)>5 for t in (x,y)]
        counts['rescue' if old else 'new',u!=old,v!=old] += 1
    return counts


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    from .study_normal_rank_t017 import OUT, PRIOR, config
    meta,tag = sys.argv[1:3]
    lo = dict(screen=500,repeat=1700)[tag]
    rows = verify_stage(OUT,PRIOR,config(),meta,tag,lo)
    if len(sys.argv)==4:
        from . import study_interleave_t017 as other, check_interleave_t017
        check_interleave_t017.verify_stage(other.OUT,PRIOR,other.config(),sys.argv[3],tag,lo)
        first = [read(other.OUT/tag/f'{i:04}.json') for i in range(lo,lo+1200)]
        print('L6 changes E035 E036',dict(overlap(first,rows)))
