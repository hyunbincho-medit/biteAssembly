"""E093. Verify full paired coverage and report ungated and gated controls."""
from collections import Counter
from pathlib import Path
import numpy as np
from .test_rim_holdout_t017 import OUT,panel,guard
from .check_relieve_t017 import verify,failures


def check():
    rows = verify(OUT,128)
    assert rows.keys()=={Path(t)/name for t,name,*_ in panel()}
    ok = True
    for mode,opp in [('full','cut'),('cut','full')]:
        for tag in ('L0','L1','tilt','lateral'):
            group = mode+'_'+tag
            counts,issues = Counter(),Counter()
            err,times,recall,sites = [],[],[],[]
            worst = blocked = n = 0
            for k,r in rows.items():
                guard()
                if k.parent.name!=group:
                    continue
                c = r['control']
                counts[r['action']] += 1
                blocked += int(c['block'])
                if r['action']!=r['again']:
                    issues['frame'] += 1
                assert ('metrics' in r)==(r['action'] in ('fit','shift','quartile'))
                other = rows[Path(opp+'_'+tag)/k.name]['control']
                for key in ('metrics','full'):
                    x = c[key]
                    assert np.isclose(x['base']['rmse'],other[key]['base']['rmse']) if key=='metrics' else x['base']==other[key]['base']
                b = c['metrics']['base']
                a = r.get('metrics',b)
                base = c['full']['base']
                if tag in ('L0','L1'):
                    assert np.allclose([base,b['rmse']],0 if tag=='L0' else .1)
                if 'metrics' in r:
                    n += 1
                    assert a['total']==b['total'] and r['drift']<=.4
                    if r['error'] is not None:
                        worst = max(worst,r['error'])
                    issues.update(failures(a))
                    if r['independent']>.5:
                        issues['dense'] += 1
                    if r['cone']['cells'] or r['flipped']['cells']:
                        issues['rim'] += 1
                    if a['rmse']>b['rmse'] or r['full']>base:
                        issues['worse'] += 1
                    recall.append(a['tp']/a['total'])
                arm = 'base' if c['block'] else 'shift'
                err.append([[b['rmse'],c['metrics']['shift']['rmse'],c['metrics'][arm]['rmse'],a['rmse']],
                            [base,c['full']['shift'],c['full'][arm],r.get('full',base)]])
                times.append(r['seconds'])
                sites.append(int(k.stem.split('-')[1]))
            assert len(err)==16 and set(Counter(sites).values())=={2}
            x = np.asarray(err)
            means = x.mean(0)
            accept = (n==0 if tag in ('L0','L1') else n>=3 and
                      np.all(means[:,3,None]<means[:,[0,2]]))
            ok &= bool(accept and not issues and worst<=1e-6)
            diff = x[:,0,3]-x[:,0,2]
            centers = [diff[np.array(sites)==i].mean() for i in range(8)]
            ci = np.percentile(np.random.default_rng(93003).choice(centers,(10000,8)).mean(1),[2.5,97.5])
            print(group,n,'blocked control',blocked,'issues',dict(issues),'frame',worst,
                  'time',np.percentile(times,[50,95]).round(4))
            if tag not in ('L0','L1') or n:
                print(dict(counts),'recall',np.mean(recall) if recall else None,
                      'base/E085/gated/E092',means.round(6),'CI',ci.round(6))
    return ok


if __name__=='__main__' and __debug__:
    print('pass',check())
