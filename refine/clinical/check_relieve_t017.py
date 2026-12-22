"""Audit E075 coverage and the joint rule without trusting producer flags."""
from collections import Counter
from hashlib import sha256
import numpy as np
from .test_relieve_t017 import SOURCE, OUT, REF, guard, read


def verify(root, n, expected=None):
    guard()
    paths = sorted(root.glob('*/*.json'))
    digest = sha256()
    result = {}
    for p in paths:
        guard()
        digest.update(p.read_bytes())
        result[p.relative_to(root)] = read(p)
    h = digest.hexdigest()
    assert len(result)==n and read(root/'done.json')==dict(n=n, sha256=h)
    assert expected is None or h==expected
    print(n,h)
    return result


def failures(r):
    rev = r['reverse']
    assert 0<=r['tp']<=r['total']<=4096 and r['total']>0
    assert 0<=r['fp'] and r['tp']+r['fp']<=r['valid']<=4096
    assert 0<=rev['deep']+rev['oblique']<=rev['valid']
    assert (rev['depth']>.5)==(rev['deep']>0)
    assert 0<=r['rmse']<np.inf and 0<=r['forward']<np.inf
    return {k for k, fail in dict(no_valid=not rev['valid'], forward=r['forward']>.5,
            reverse=rev['deep'], oblique=rev['oblique'], invisible=r['apex'] is None,
            apex=r['apex'] is not None and r['apex']>.5, contact=r['tp']*2<r['total']).items() if fail}


def summarize(rows, keys):
    counts, avg = {}, {}
    for k in keys:
        a = [r[k] for r in rows]
        reasons = [failures(r) for r in a]
        errors = np.array([r['rmse'] for r in a])
        counts[k] = reasons.count(set())
        avg[k] = errors.mean()
        print(k,'n, joint, fail',len(a),counts[k],dict(Counter(t for f in reasons for t in f)),
              'mean median p95',np.round([avg[k],*np.percentile(errors,[50,95])],6),
              'recall mean',round(np.mean([r['tp']/r['total'] for r in a]),5),
              'tp0',sum(r['tp']==0 for r in a))
    return counts, avg


def check():
    src = verify(SOURCE,67,REF)
    data = verify(OUT,67)
    assert src.keys()==data.keys()
    rows = []
    for path,r in data.items():
        s = src[path]
        assert r['accepted']==s['accepted']
        if r['accepted']:
            assert r['count']==s['first']['deep']
        assert ('metrics' in r)==bool(r.get('count'))
        if 'metrics' in r:
            assert r['count']==1 and 0<=r['error']<=1.e-6
            a = r['metrics']
            assert len({v['total'] for v in a.values()})==1
            assert a['base']['reverse']==s['first'] and abs(a['base']['apex']-s['apex'])<1.e-7
            rows.append(a)
    assert len(rows)==32
    print('max_frame',max(r.get('error',0) for r in data.values()))
    n,m = summarize(rows, ('base','rollback','shift','twist'))
    return n['twist']>=16 and n['twist']>n['shift'] and m['twist']<m['shift']


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('pass',check())
