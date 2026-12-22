"""Check E023 stored corrections using an independent polar factor."""
from collections import Counter
import sys
import numpy as np
from .study_rollback_t017 import OUT,PRIOR,read,config,digest,passes
from .check_route_t017 import flags_for,describe,sealed,guard

META = '4bbdc1e118919374d0145e7349ff49cc552db0c1300db0cb9a97dd8de351afb0'


def audit(tag):
    guard()
    assert digest(OUT/'manifest.json')==META and config()==read(OUT/'manifest.json')
    d = OUT/tag
    lo = dict(screen=500,repeat=1700)[tag]
    h = sealed(d,1200,META)
    assert len(list(d.glob('[0-9]*.json')))==1200
    s = read(d/'summary.json')
    assert passes(s)==read(d/'done.json')['passed']
    if (OUT/'exit').exists():
        assert (OUT/'exit').read_text().strip()=='0'
        sealed(OUT,read(OUT/'progress.json')['completed'],META)
        assert s==read(OUT/'summary.json')[tag]
    rows = []
    fractions = Counter()
    for i in range(lo,lo+1200):
        guard()
        a,b = [read(p/f'{i:04}.json') for p in (PRIOR/tag,d)]
        assert a['controls']==b['controls']
        for k,c,old,t in zip((0,4,6),a['controls'],a['trials'],b['trials'],strict=True):
            assert k==c['level']==old['level']==t['level']
            assert old['result']==t['previous'] and old['previous']==t['anchor'] and old['retain']==t['retain']
            x,y = c['initial']['stats'],old['result']['stats']
            z,info = t['result'],t['info']
            active = x['valid']>=100 and min(x['contact_mm2'],y['contact_mm2'],y['suspected_mm2'])>0 and x['suspected_mm2']==0
            assert active==(info['action']!='unchanged')
            if info['action']!='partial':
                assert z==old['result']
                continue
            assert z['stats']['depth_mm']==z['stats']['suspected_mm2']==0 and z['stats']['valid']>=100
            assert .7<=info['overlap']<=1
            f = info['fraction']
            assert f in (.9375,.875,.75,.5)
            fractions[k,f] += 1
            u,v,w = [np.array(r['pose'])[:3,:3] for r in (c['initial'],old['result'],z)]
            m = (1-f)*u+f*v
            eig,vec = np.linalg.eigh(m.T@m)
            assert min(eig)>0 and np.linalg.det(w)>0
            assert np.max(abs(w-m@vec@np.diag(eig**-.5)@vec.T))<1e-8
        rows.append(b)
    print(tag,h,passes(s),fractions)
    describe(rows,s,flags_for(rows,lo))
    for k,v in s.items():
        print(k,'vs E021 ge05, max delta',v['vs_anchor']['ge05'],round(v['vs_anchor']['max_delta'],6))


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
