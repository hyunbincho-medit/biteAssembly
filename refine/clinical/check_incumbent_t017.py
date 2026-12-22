"""Check paired timings, bounds, archived branch parity and conditional release."""
from statistics import median
import sys
from .study_incumbent_t017 import OUT, PRIOR, config, digest, sealed, audit, read, require_resources


def check(meta, tag):
    assert digest(OUT/'manifest.json')==meta and config()==read(OUT/'manifest.json')
    result = audit(OUT,meta,tag)
    lo,hi = {'pilot':(1700,1740),'repeat':(1740,1900)}[tag]
    if tag=='repeat':
        assert read(OUT/'pilot/done.json')['passed'] and sealed(OUT/'pilot',40,meta)
    costs = {k:[] for k in ('L4','L6')}
    for i in range(lo,hi):
        require_resources()
        name = f'{i:04}.json'
        r,p = [read(folder/tag/name) for folder in (OUT,PRIOR)]
        for k,t in r['trials'].items():
            ref = p['trials'][k]
            assert 0<=t['pairs']<=t['old_pairs']==ref['pairs']
            assert all(t[a]==ref[a] for a in ('hits','misses','action','route'))
            costs[k].append((t['old_pairs'],t['pairs'],t['route'],r['build']+t['optimized']))
    for k,g in costs.items():
        print(k,'pairs',sum(x[0] for x in g),sum(x[1] for x in g))
        for mode in ('keep','search'):
            v = [t for _,_,route,t in g if (route=='keep')==(mode=='keep')]
            if v:
                print(mode,len(v),round(median(v),5),'over2',sum(x>2 for x in v))
    print(tag,result)


if __name__=='__main__':
    for tag in sys.argv[2:]:
        check(sys.argv[1],tag)
