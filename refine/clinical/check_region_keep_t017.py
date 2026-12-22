"""E066. Account for every E065 entry, frame error and dense comparisons."""
from collections import Counter
import numpy as np
from .test_region_keep_t017 import guard,read,seal,OUT,PANEL,MODES


def check():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json') and meta['n']==24
    expected = {p.relative_to(PANEL) for p in PANEL.glob('*/*.json') if read(p).get('decision')}
    assert expected=={p.relative_to(OUT) for p in OUT.glob('*/*.json')}
    print(meta)
    ok = True
    for mode in MODES:
        guard()
        rows = [read(OUT/p) for p in sorted(expected) if p.stem==mode]
        assert len(rows)==12
        c = Counter()
        times = []
        for r in rows:
            assert 0<=r['error']<np.inf and 0<r['seconds']<np.inf
            times.append(r['seconds'])
            c['mismatch']+=int(not r['match'] or r['decision']!=dict(action='regions',votes=1,reason='accepted'))
            c['frame']+=int(r['decision']!=r['reframed'] or r['error']>1.e-6)
            s = r['selected']
            totals = set()
            for key in ('e045','e061','selected'):
                a = r[key]
                assert 0<=a['rmse']<np.inf and 0<=a['depth']<np.inf
                assert min(a['tp'],a['fp'],a['fn'])>=0 and a['tp']+a['fp']+a['fn']<=4096
                totals.add(a['tp']+a['fn'])
                for k in ('rmse','depth','fn'):
                    c[k]+=int(s[k]>a[k])
            assert len(totals)==1 and min(totals)>0
        print(mode,dict(c),'frame max',max(r['error'] for r in rows),
              'time mean/median/p95',np.round([np.mean(times),*np.percentile(times,[50,95])],4))
        for key in ('e045','e061','selected'):
            tp,fp,fn = [sum(r[key][k] for r in rows) for k in ('tp','fp','fn')]
            x = np.array([r[key]['rmse'] for r in rows])
            print(key,'mean median tail',round(float(x.mean()),6),round(float(np.median(x)),6),
                  int((x>5).sum()),'tp fp fn',tp,fp,fn,'precision recall',
                  round(tp/(tp+fp),6) if tp+fp else None,round(tp/(tp+fn),6))
        ok &= not any(c.values())
    return ok


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('pass',check())
