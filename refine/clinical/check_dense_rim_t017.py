"""Independent paired confusion counts for E063, separated by E061 decision."""
import numpy as np
from .test_dense_rim_t017 import guard,read,seal,OUT,SOURCE


def check():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json') and meta['n']==10
    print(meta)
    groups = {'rescue':[],'rollback':[]}
    for p in SOURCE.glob('*/*.json'):
        guard()
        ref = read(p)
        if ref['action'] not in groups:
            continue
        r = read(OUT/p.relative_to(SOURCE))
        assert r['action']==ref['action']
        totals = set()
        for key in ('base','selected','rival'):
            q = r[key]
            a,b,c = [q[k] for k in ('tp','fp','fn')]
            assert 0<=min(a,b,c) and a+b+c<=4096 and a+b+q['pen']<=q['valid']<=4096
            assert q['pen']>=0 and (q['pen']==0)==(q['depth']==0)
            assert 0<=q['rmse']<np.inf
            totals.add(a+c)
        assert len(totals)==1 and min(totals)>0
        if r['action']=='rescue':
            assert r['selected']==r['rival'] and r['info']['stats']==ref['geometry']
        groups[r['action']].append(r)
    assert [len(v) for v in groups.values()]==[9,1]
    for group,rows in groups.items():
        for key in ('base','selected','rival'):
            if key=='rival' and group=='rescue':
                continue
            tp,fp,fn,pen = [sum(r[key][k] for r in rows) for k in ('tp','fp','fn','pen')]
            print(group,key,'mean',round(float(np.mean([r[key]['rmse'] for r in rows])),6),
                  'tp fp fn pen',tp,fp,fn,pen,'precision',round(tp/(tp+fp),6) if tp+fp else None,
                  'recall',round(tp/(tp+fn),6))
    s = groups['rollback'][0]['info']
    print('diagnostic',s['motion'],s['angle'],s['loss'],s['unresolved'],s['stats']['contact_mm2'])
    cases = [(r['base'],r['selected']) for r in groups['rescue']]
    failures = [sum(b[k]>a[k] for a,b in cases) for k in ('rmse','pen','depth','fn')]
    print('worse RMSE, pen, depth, missed contacts',failures)
    return not any(failures)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('pass on rescues only',check())
