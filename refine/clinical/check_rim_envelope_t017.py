"""E091. Paired full and cut controls plus site-cluster uncertainty."""
from collections import Counter
from pathlib import Path
import numpy as np
from .test_rim_envelope_t017 import OUT,guard
from .test_rim_reference_t017 import SOURCE,REF
from .check_interior_fit_t017 import summarize,verify


def paired(rows,group):
    delta = {}
    for p,r in rows.items():
        if p.parent.name!=group:
            continue
        c = r['control']['metrics']
        a = r.get('metrics',c['base'])
        site = p.stem.split('-')[1]
        delta.setdefault(site,[]).append(a['rmse']-c['shift']['rmse'])
    assert len(delta)==8 and all(len(v)==4 for v in delta.values())
    x = np.array([np.mean(v) for v in delta.values()])
    gen = np.random.default_rng(91003)
    means = gen.choice(x,(10000,len(x))).mean(1)
    print(group,'mean delta/CI vs E085',np.round([x.mean(),*np.percentile(means,[2.5,97.5])],6))


def check():
    guard()
    src = verify(SOURCE,24,REF)
    data = verify(OUT,216)
    counts = Counter()
    for p,row in src.items():
        tests = data[Path('prior_'+p.parent.name)/p.name]
        assert len(tests)==4 and all(type(t) is bool for t in tests)
        counts[bool(row['original']['hits']),tests[0],len(set(tests))>1] += 1
    print('original/worst/mismatch',dict(counts))
    common = all((not a or b) and not c for a,b,c in counts)
    for mode in ('full','cut'):
        selected,old = {},{}
        residual = 0
        for p,r in data.items():
            if not p.parent.name.startswith(mode+'_'):
                continue
            key = Path('new_'+p.parent.name.split('_')[1])/p.name
            assert key not in selected
            selected[key] = r
            c = r['control']
            old[key] = {k:dict(base=c[k]['base'],selected=c[k]['shift']) for k in ('metrics','full')}
            if r['action']=='fit':
                residual += bool(r['cone']['cells'] or r['flipped']['cells'])
            other = Path(('cut_' if mode=='full' else 'full_')+p.parent.name.split('_')[1])/p.name
            assert data[other]['control']['full']['base']==c['full']['base']
            assert data[other]['control']['metrics']['base']['rmse']==c['metrics']['base']['rmse']
        assert len(selected)==96
        print(mode,'residual',residual)
        passed = summarize(selected,old)
        for group in ('new_tilt','new_lateral'):
            paired(selected,group)
        print(mode,'pass',bool(common and passed and not residual))


if __name__=='__main__' and __debug__:
    check()
