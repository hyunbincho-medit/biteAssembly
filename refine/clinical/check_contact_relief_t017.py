"""E076. Separate false proposals, unmatched warnings and residual failures."""
from collections import Counter
import numpy as np
from .test_contact_relief_t017 import OUT, SHAPES, SITES, HEIGHTS
from .check_relieve_t017 import verify, failures, summarize


def check():
    data = verify(OUT,48)
    assert {str(k) for k in data}=={f'{k}/{i}-{h}.json' for k in range(len(SHAPES))
                                      for i in range(len(SITES)) for h in HEIGHTS}
    rows, false, missed, multi = [], 0, 0, 0
    for p,r in data.items():
        a = r['metrics']
        b = a['base']
        assert r['n']==b['reverse']['deep'] and b['apex'] is not None
        assert 0<=r["error"]<np.inf
        assert len({item['total'] for item in a.values()})==1
        positive = b['apex']>.5
        weak = p.name.endswith('-0.29.json')
        if r['n']==1:
            assert set(a)=={'base','shift','twist','contact'}
            false += int(weak or not positive)
            if positive:
                rows.append(a)
        else:
            assert set(a)=={'base'}
            multi += int(r['n']>1)
            missed += int(positive and not r['n'])
    print('false missed multi',false,missed,multi,'max frame',max(r['error'] for r in data.values()))
    print('signals',Counter(r['n'] for r in data.values()))
    if not rows:
        return False
    n, m = summarize(rows, ('base','shift','twist','contact'))
    def recall(k):
        return np.mean([a[k]['tp']/a[k]['total'] for a in rows])
    print('paired transitions twist/contact',Counter(tuple(not failures(a[k]) for k in
                                                            ('twist','contact')) for a in rows))
    return (all(r["error"]<=1.e-6 for r in data.values()) and len(rows)>=24 and not false and n['contact']>n['twist']
            and m['contact']<=m['twist']+.05 and recall('contact')>recall('twist')
            and all(not failures(a['contact'])-{'contact','oblique'} for a in rows))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('pass',check())
