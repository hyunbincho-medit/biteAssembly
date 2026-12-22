"""Independent matched summaries. Unselected rows preserve the initial pose."""
from collections import Counter
import numpy as np
from .test_interior_fit_t017 import OUT,SOURCE,REF,guard
from .check_relieve_t017 import verify,failures


def summarize(rows,old):
    ok = True
    for group in ('new_neutral','new_tilt','new_lateral'):
        counts,issues = Counter(),Counter()
        elapsed,errors,recall = [],[],[]
        cone = Counter()
        worst = 0.
        for k,r in rows.items():
            guard()
            if k.parent.name!=group:
                continue
            prev = old[k]
            b = prev['metrics']['base']
            other = prev['metrics'].get('selected',b)
            full = prev['full']
            a = r.get('metrics',b)
            e = r.get('full',full['base'])
            counts[r['action']] += 1
            if r['action']!=r['again']:
                issues['frame'] += 1
            assert (r['action']=='fit')==('metrics' in r)
            if 'metrics' in r:
                assert r['drift']<=.4 and a['total']==b['total']
                if r['error'] is not None:
                    worst = max(worst,r['error'])
                issues.update(failures(a))
                if r['independent']>.5:
                    issues['dense'] += 1
                if e>full['base'] or a['rmse']>b['rmse']:
                    issues['worse'] += 1
                cone[bool(r['cone']['cells']),bool(r['flipped']['cells'])] += 1
                recall.append(a['tp']/a['total'])
            errors.append([b['rmse'],other['rmse'],a['rmse'],full['base'],full.get('selected',full['base']),e])
            elapsed.append(r['seconds'])
        assert len(errors)==32
        means = np.mean(errors,0).reshape(2,3)
        valid = counts['fit']==0 if group=='new_neutral' else (
            counts['fit']>=6 and np.all(means[:,2,None]<means[:,:2]))
        print(group,dict(counts),'issues',dict(issues),'frame',worst,'cone',dict(cone),
              'recall',np.mean(recall) if recall else None,'means',means.round(6),
              'time',np.percentile(elapsed,[50,95]).round(4))
        ok &= bool(valid and not issues and worst<=1e-6)
    return ok


def check():
    old = verify(SOURCE,158,REF)
    rows = verify(OUT,96)
    assert rows.keys()=={k for k in old if k.parent.name.startswith('new_')}
    return summarize(rows,old)


if __name__=='__main__' and __debug__:
    print('pass',check())
