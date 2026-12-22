"""Independently reconstruct E021 decisions and audit paired scores."""
from collections import Counter
from math import isfinite
import sys
from .check_replica_t017 import describe
from .check_strata_t017 import sealed
from .check_trials_t017 import guard
from .study_route_t017 import OUT, freeze, read, digest, sources, ROOT, require_resources


def flags_for(rows,lo):
    q = ROOT/('E014/quality2' if lo==500 else 'E014/quality3')
    assert (q/'exit').read_text().strip()=='0'
    sealed(q,1200,digest(q/'manifest.json'))
    flags = []
    for i,r in enumerate(rows,lo):
        guard()
        z = read(q/f'{i:04}.json')
        assert isfinite(z['gap']) and z['floating']==(z['gap']>.5)
        for t in r['trials']:
            v = t.get('anchor',t['previous'])
            assert z['trials'][f"L{t['level']}"]['e014']==[round(v['rmse'],10),v['lost']]
        flags.append(z['floating'])
    return flags


def audit(tag):
    require_resources()
    meta = digest(OUT/'manifest.json')
    assert freeze()==read(OUT/'manifest.json')
    lo = dict(screen=500,repeat=1700)[tag]
    p = OUT/tag
    h = sealed(p,1200,meta)
    assert len(list(p.glob('[0-9]*.json')))==1200
    s = read(p/'summary.json')
    if (OUT/'exit').exists():
        assert (OUT/'exit').read_text().strip()=='0'
        sealed(OUT,read(OUT/'progress.json')['completed'],meta)
        assert read(OUT/'summary.json')[tag]==s
    rows = []
    for i in range(lo,lo+1200):
        guard()
        row = read(p/f'{i:04}.json')
        a,b,c = sources(i)
        assert row['controls']==a['controls']
        for t,r,x,y in zip(row['trials'],a['trials'],b['trials'],c['trials'],strict=True):
            assert t['level']==x['level']==y['level']==r['level']
            assert t['previous']==r['result'] and t['retain']==r['retain']
            choices = [(label,v) for label,v in [('strong',x),('bounded',y)] if v['info']['action']!='unchanged']
            assert len(choices)<=1
            label,chosen = choices[0] if choices else ('keep',y)
            assert t['route']==label and t['result']==chosen['result'] and t['info']==chosen['info']
            assert abs(t['seconds']-x['seconds']-y['seconds'])<1e-10
        rows.append(row)
    print(tag,meta,h,read(p/'done.json')['passed'])
    describe(rows,s,flags_for(rows,lo))
    print('L6 seconds',*[round(v,4) for v in s['L6']['seconds']])
    print('L6 tails',*[round(v,5) for v in s['L6']['vs_anchor']['after']['p90_95_99']])
    print('L6 remaining',Counter(t['route'] for r in rows for t in r['trials'][2:]
                                 if round(t['result']['rmse'],10)>5))


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
