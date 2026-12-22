"""Audit held train remainder before or after post-hoc quality grouping."""
from collections import Counter
from math import isfinite
from .check_replica_t017 import verify_action,describe
from .check_trials_t017 import guard,BASE,read,digest
from .check_strata_t017 import sealed
from .check_bounded_t017 import OUT as BOUND,META as BM

OUT = BASE/'E021/remainder1'
META = 'dda6f798bfaccbd79d0a8760ef69de1f58f5b794cf3154939ff11a0d8764600e'


def audit():
    guard()
    assert digest(OUT/'manifest.json')==META
    cfg = read(OUT/'manifest.json')
    assert cfg['inputs']==read(BOUND/'manifest.json')['inputs'][2400:]
    assert cfg['source']==sealed(BOUND/'holdout',511,BM)
    p = OUT/'holdout'
    h = sealed(p,511,META)
    s = read(p/'summary.json')
    quality = OUT/'quality'
    merge = (quality/'done.json').exists()
    if merge:
        sealed(quality,511,META)
    if (OUT/'exit').exists():
        assert (OUT/'exit').read_text().strip()=='0' and merge
        sealed(OUT,511,META)
        assert read(OUT/'summary.json')==dict(holdout=s,quality=read(quality/'summary.json'))
    flags,rows = [],[]
    for i in range(2900,3411):
        guard()
        name = f'{i:04}.json'
        a,b,c,d = [read(k/name) for k in (BOUND/'holdout/raw/anchor',BOUND/'holdout',OUT/'strong',p)]
        assert a['controls']==b['controls']==c['controls']==d['controls']
        if merge:
            q = read(quality/name)
            assert isfinite(q['gap']) and q['floating']==(q['gap']>.5)
            flags.append(q['floating'])
        else:
            flags.append(None)
        for k,x,t,y,z,r in zip((0,4,6),a['controls'],a['trials'],b['trials'],c['trials'],d['trials'],strict=True):
            assert k==x['level']==t['level']==y['level']==z['level']==r['level']
            assert t['result']==y['previous']==z['previous']==r['previous']
            if z['info']['action']=='weak':
                assert 0<=z['info']['motion']<=8 and 1<=z['info']['accepted']<=6
                verify_action(dict(z,info=dict(action='rejected')),x,t['result'])
            else:
                verify_action(z,x,t['result'])
            if z['info']['action']=='tangent':
                assert z['result']['stats']['contact_mm2']>=100
            active = [(label,v) for label,v in (('bounded',y),('strong',z)) if v['info']['action']!='unchanged']
            assert len(active)<=1
            route,chosen = active[0] if active else ('keep',y)
            assert r['route']==route and r['result']==chosen['result'] and r['info']==chosen['info']
            assert abs(r['seconds']-y['seconds']-z['seconds'])<1e-9
            if merge:
                methods = dict(initial=x['initial'],baseline=x['baseline'],e014=t['result'],
                               e019=z['result'],e020=y['result'],e021=r['result'])
                for method,u in methods.items():
                    assert q['trials'][f'L{k}'][method]==[round(u['rmse'],10),u['lost']]
        rows.append(d)
    print('holdout',h,read(p/'done.json')['passed'],'quality',merge)
    describe(rows,s,flags)
    for k,v in s.items():
        z = v['vs_baseline']
        print(k,'baseline',round(z['before']['mean'],6),z['before']['over5'],z['new5'],z['rescued5'],
              z['loss_up'],z['loss_down'],'time',round(v['seconds'][0],5))


if __name__=='__main__':
    audit()
