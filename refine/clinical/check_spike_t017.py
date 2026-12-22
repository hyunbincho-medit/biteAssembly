"""Account for gated and skipped inputs, distinguish failed visibility from low depth."""
from collections import Counter
import numpy as np
from .test_spike_t017 import SOURCES,SITES,HEIGHTS,read,seal,guard,OUT


def accepted(r):
    return r.get('info',{}).get('action') in ('regions','consensus')


def missed(r):
    s = r['selected']
    return s['forward']==0 and s['apex'] is not None and s['apex']>.5


def check(folder=OUT,sources=SOURCES,sites=SITES):
    guard()
    meta = seal(folder)
    assert meta==read(folder/'done.json')
    expected = {folder/name/f'{i}-{h}.json' for name in sources for i in range(len(sites)) for h in HEIGHTS}
    assert expected==set(folder.glob('*/*.json'))
    print(meta)
    total = 0
    for h in HEIGHTS:
        rows = [read(p) for p in sorted(expected) if p.name.endswith(f'-{h}.json')]
        kept = [r for r in rows if r['base']=='keep']
        changes = [r for r in kept if accepted(r)]
        for r in kept:
            for key in ('prior','old','selected'):
                s = r[key]
                assert all(0<=s[k]<np.inf for k in ('rmse','contact','forward'))
                assert s['apex'] is None or abs(s['apex'])<=2+1.e-10
        assert all(r['selected']['forward']==0 for r in changes)
        deep = [r for r in changes if missed(r)]
        total += len(deep)
        depths = [r['selected']['apex'] for r in changes if r['selected']['apex'] is not None]
        print(h,Counter(r['base'] for r in rows),Counter(r['info']['action'] for r in kept),
              'unknown',len(changes)-len(depths),'missed',len(deep),'maximum',max(depths,default=None),
              'old/prior <=.5',*[sum(r[k]['apex'] is not None and r[k]['apex']<=.5 for r in deep)
                                 for k in ('old','prior')])
        if changes:
            print('rmse',*[np.mean([r[k]['rmse'] for r in changes]) for k in ('old','prior','selected')])
    return total


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('missed',check())
