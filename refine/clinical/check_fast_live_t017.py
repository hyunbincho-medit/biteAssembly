"""Recompute E027 stage timings, paired intervals and mismatch counts."""
from collections import Counter
from math import isfinite
from statistics import median,fmean
import sys
import numpy as np
from .study_fast_live_t017 import OUT,config,require_resources,read,digest,sealed

META = '0795584c9b45c8f3ad7d3cc717c3798985efa69fc2d044007bc2a8920341efae'


def audit(tag):
    require_resources()
    assert digest(OUT/'manifest.json')==META and read(OUT/'manifest.json')==config()
    lo,hi = dict(pilot=(1700,1740),repeat=(1740,1900))[tag]
    d = OUT/tag
    assert len(list(d.glob('[0-9]*.json')))==hi-lo
    h = sealed(d,hi-lo,META)
    s = read(d/'summary.json')
    if (OUT/'exit').exists():
        assert (OUT/'exit').read_text().strip()=='0'
        sealed(OUT,read(OUT/'progress.json')['completed'],META)
        assert read(OUT/'summary.json')[tag]==s
    print(tag,h)
    rows = []
    for i in range(lo,hi):
        require_resources()
        r = read(d/f'{i:04}.json')
        assert r['build']>0 and r['passed']==all(t['equal'] and t['archived'] for t in r['trials'].values())
        for j,k in ((1,'L4'),(2,'L6')):
            t = r['trials'][k]
            assert t['reverse']==bool((i+j)%2)
            assert all(isfinite(t[label]) and t[label]>0 for label in ('original','optimized'))
            if t['equal']:
                assert t['max_abs']==0
        rows.append(r)
    for k,v in s.items():
        g = [r['trials'][k] for r in rows]
        a,b = [[r['build']+r['trials'][k][method] for r in rows] for method in ('original','optimized')]
        for key,x in (('before',a),('after',b)):
            assert np.allclose(v[key],[fmean(x),median(x),np.percentile(x,95)],atol=1e-12,rtol=0)
        ratio = median(x/y for x,y in zip(a,b))
        delta = [y-x for x,y in zip(a,b)]
        ci = np.percentile(np.random.default_rng(17).choice(delta,(2000,len(g))).mean(1),[2.5,97.5])
        assert abs(ratio-v['median_ratio'])<1e-12 and np.allclose(ci,v['mean_ci'],rtol=0,atol=1e-12)
        assert v['equal']==all(t['equal'] and t['archived'] for t in g)
        print(k,len(g),Counter(t['route'] for t in g),sum(not t['equal'] for t in g),
              sum(not t['archived'] for t in g),*[round(x,5) for x in (*v['before'],*v['after'],ratio,*ci)])
    ok = all(t['equal'] for t in s.values()) and s['L6']['mean_ci'][1]<0
    assert ok==read(d/'done.json')['passed']
    print('pass',ok)


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
