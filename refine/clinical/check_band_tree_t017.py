"""Independent E024 paired timing checks. No benchmark data are loaded."""
from statistics import median
from math import isfinite
import sys
import numpy as np
from .study_band_tree_t017 import config,OUT,active,read,sealed,require_resources,digest

META = '7548df00a5cfab6cb1e07c26850a350c919cefbfca048976060b2e0286c9fbdf'


def audit(tag):
    require_resources()
    assert config()==read(OUT/'manifest.json') and digest(OUT/'manifest.json')==META
    d = OUT/tag
    n = read(d/'done.json')['n']
    h = sealed(d,n,META)
    s = read(d/'summary.json')
    assert n==s['n']==len(list(d.glob('[0-9]*.json')))
    if (OUT/'exit').exists():
        assert (OUT/'exit').read_text().strip()=='0'
        sealed(OUT,read(OUT/'progress.json')['completed'],META)
        assert s==read(OUT/'summary.json')[tag]
    ids = active()
    indices = dict(pilot=ids[:12],repeat=ids[12:])[tag]
    assert n<=len(indices)
    sums = []
    good = True
    count = 0
    for i in indices[:n]:
        require_resources()
        r = read(d/f'{i:04}.json')
        assert good and 1<=len(r['pairs'])<=6
        for j,item in enumerate(r['pairs']):
            assert good and item['reverse']==bool((i+j)%2)
            good = item['equal']
            assert all(isfinite(item[k]) and item[k]>0 for k in ('original','shortened'))
            assert not good or item['max_abs']==0
            count += 1
        assert r['passed']==good
        assert not good or len(r['pairs'])==6
        sums.append([sum(v[k] for v in r['pairs']) for k in ('original','shortened')])
    assert s['equal']==good and s['solves']==count
    assert not good or n==len(indices)
    x,y = zip(*sums)
    speed = median(a/b for a,b in sums)
    assert (median(x),median(y),speed)==(s['before'],s['after'],s['speed'])
    delta = np.array([b-a for a,b in sums])
    sample = np.random.default_rng(17).choice(delta,size=(2000,n),replace=True)
    ci = np.percentile(sample.mean(1),[2.5,97.5])
    assert np.allclose(s['delta_ci'],ci,rtol=0,atol=1e-12)
    passed = good and speed>=1.25 and ci[1]<0
    assert passed==read(d/'done.json')['passed']
    print(tag,h,n,count,good,passed,*[round(v,5) for v in (median(x),median(y),speed,*ci)])


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
