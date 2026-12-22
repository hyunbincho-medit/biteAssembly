"""Reconstruct denominator and paired timing for E068."""
from collections import Counter
import numpy as np
from .test_reuse_region_t017 import OUT,SOURCE,PANEL,guard,seal,read


def check():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json')
    expected = {OUT/'negative'/p.name for p in (SOURCE/'negative').glob('*.json')
                if read(p)['action']=='keep'}
    expected |= {OUT/'panel'/(p.parent.name+'.json') for p in PANEL.glob('*/flat.json')
                 if read(p)['base']['action']=='keep'}
    assert expected==set(OUT.glob('*/*.json')) and meta['n']==len(expected)
    rows = sorted((read(p) for p in expected),key=lambda r:r['order'])
    assert [r['order'] for r in rows]==list(range(len(rows)))
    actions = []
    for row in rows:
        for k in ('pose','info'):
            assert row['base'][k]==row['reuse'][k]
        actions.append(row['base']['info']['action'])
    print(meta,Counter(actions))
    times = np.array([[r[k]['seconds'] for k in ('base','reuse')] for r in rows])
    assert np.isfinite(times).all() and times.min()>0
    changed = np.array(actions)!='keep'
    for label,mask in [('all',np.ones(len(rows),bool)),('keep',~changed),('change',changed)]:
        a,b = times[mask].T
        if not len(a):
            continue
        ratio = np.median(a/b)
        ci = np.percentile(np.random.default_rng(17).choice(b-a,(2000,len(a))).mean(1),[2.5,97.5])
        print(label,len(a),'means',a.mean(),b.mean(),'median ratio',ratio,'CI',ci)
    return bool(changed.any() and ratio>=1.2 and ci[1]<0 and times[:,1].mean()<times[:,0].mean())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('pass',check())
