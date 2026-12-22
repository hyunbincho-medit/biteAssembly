"""Recompute E028/E029 from per-case timing records, with separate stage checks."""
from collections import Counter
from statistics import fmean, median
import sys
import numpy as np
from .study_cache_t017 import OUT, config, read, digest, sealed, require_resources

META = '9a4446d52594ef809eb414a71553c7d3417509988656b52f2089d0ab2839faf2'


def audit(folder, meta, tag):
    require_resources()
    assert digest(folder/'manifest.json') == meta
    d = folder/tag
    lo, hi = {'pilot':(1700,1740), 'repeat':(1740,1900)}[tag]
    n = hi-lo
    h = sealed(d,n,meta)
    s = read(d/'summary.json')
    assert set(s)=={'L4','L6'} and len(list(d.glob('[0-9]*.json')))==n
    rows = []
    for i in range(lo,hi):
        require_resources()
        r = read(d/f'{i:04}.json')
        assert r['build']>0 and set(r['trials'])==set(s)
        assert r['passed']==all(t['equal'] and t['archived'] for t in r['trials'].values())
        for j,k in enumerate(('L4','L6'),1):
            t = r['trials'][k]
            assert t['reverse']==bool((i+j)%2)
            assert t['misses']>0 and t['hits']>=0 and (not t['equal'] or t['max_abs']==0)
            assert min(t['original'],t['optimized'])>0
        rows.append(r)
    print(tag,h)
    for k,v in s.items():
        g = [r['trials'][k] for r in rows]
        a,b = [[r['build']+r['trials'][k][method] for r in rows] for method in ('original','optimized')]
        for key,x in (('before',a),('after',b)):
            assert np.allclose(v[key],[fmean(x),median(x),np.percentile(x,95)],atol=1e-12,rtol=0)
        assert abs(median(x/y for x,y in zip(a,b))-v['median_ratio'])<1e-12
        delta = [y-x for x,y in zip(a,b)]
        ci = np.percentile(np.random.default_rng(17).choice(delta,(2000,n)).mean(1),[2.5,97.5])
        assert np.allclose(v['mean_ci'],ci,rtol=0,atol=1e-12)
        assert v['equal']==all(t['equal'] and t['archived'] for t in g)
        for field in ('hits','misses'):
            assert v[field]==sum(t[field] for t in g)
        print(k,n,Counter(t['route'] for t in g),v['equal'],v['hits'],v['misses'],
              *[round(x,5) for x in (*v['before'],*v['after'],v['median_ratio'],*ci)],
              'within2',sum(x<=2 for x in b))
    ok = all(v['equal'] and v['mean_ci'][1]<0 for v in s.values())
    assert read(d/'done.json')['passed']==ok
    if (folder/'exit').exists():
        assert (folder/'exit').read_text().strip()=='0'
        sealed(folder,read(folder/'progress.json')['completed'],meta)
        assert read(folder/'summary.json')[tag]==s
    return ok


def verify():
    assert digest(OUT/'manifest.json')==META and config()==read(OUT/'manifest.json')


if __name__=='__main__':
    verify()
    for tag in sys.argv[1:]:
        print('pass',audit(OUT,META,tag))
