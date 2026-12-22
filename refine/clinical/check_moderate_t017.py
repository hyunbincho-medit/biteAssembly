"""Reconstruct E022 gate, motion constraints, reference scores and gap strata."""
from collections import Counter
from math import isclose
import sys
from .check_trials_t017 import guard,angle
from .check_route_t017 import flags_for,describe
from .study_moderate_t017 import OUT,PRIOR,read,config,digest,sealed,advance

META = '16928eddbaced0780024f142a03ed4368ad13b71582125a228946837943b7f18'


def verify(c,ref,t):
    assert ref['previous']==t['anchor'] and ref['result']==t['previous']
    assert ref['retain']==t['retain']
    a,b = c['initial']['stats'],ref['previous']['stats']
    active = (a['depth_mm']>=.5 and a['depth_mm']<1.5 and 0<=a['contact_mm2']<=20
              and a['suspected_mm2']>0 and b['valid']>=100 and 0<=b['contact_mm2']<50)
    info,y = t['info'],t['result']
    action = info['action']
    assert active==(action!='unchanged')
    if active:
        assert ref['route']=='keep' and t['anchor']==t['previous']
        assert sum(info['rejects'].values())+info['accepted']==(0 if action=='ambiguous' else 6)
    if action!='moderate':
        assert action in ('rejected','ambiguous','tie','unchanged') and y==ref['result']
        return
    s = y['stats']
    assert s['contact_mm2']>=100 and s['valid']>=b['valid']
    assert s['depth_mm']<=b['depth_mm'] and s['suspected_mm2']<=b['suspected_mm2']
    assert angle(c['initial']['pose'],y['pose'])<=12.0001
    assert 0<=info['motion']<=6 and 1<=info['accepted']<=6
    assert abs(y['rmse']-c['initial']['rmse'])<=info['motion']+1e-7


def audit(tag):
    guard()
    assert config()==read(OUT/'manifest.json') and digest(OUT/'manifest.json')==META
    lo = dict(screen=500,repeat=1700)[tag]
    d = OUT/tag
    h = sealed(d,1200,META)
    assert len(list(d.glob('[0-9]*.json')))==1200
    s = read(d/'summary.json')
    assert advance(s)==read(d/'done.json')['passed']
    if (OUT/'exit').exists():
        assert (OUT/'exit').read_text().strip()=='0'
        sealed(OUT,read(OUT/'progress.json')['completed'],META)
        assert read(OUT/'summary.json')[tag]==s
    rows = []
    rej = Counter()
    for i in range(lo,lo+1200):
        guard()
        r,z = [read(p/f'{i:04}.json') for p in (PRIOR/tag,d)]
        assert r['controls']==z['controls']
        for k,c,b,t in zip((0,4,6),r['controls'],r['trials'],z['trials'],strict=True):
            assert k==c['level']==b['level']==t['level']
            verify(c,b,t)
            if k==6:
                rej.update(t['info'].get('rejects',{}))
        rows.append(z)
    print(tag,h,advance(s))
    describe(rows,s,flags_for(rows,lo))
    print('L6 rejection',rej,'times',*[round(x,5) for x in s['L6']['seconds']])


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
