"""E083. Preserve the full denominators and report the reference-depth stratum."""
from collections import Counter
import numpy as np
from .test_closure_relief_t017 import OUT,PREV,guard
from .check_relieve_t017 import verify,failures


def summarize(rows):
    arr = np.array([[r[k]['rmse'] for k in ('base','prior','after')] for r in rows])
    print('base prior after means',arr.mean(0).round(6),'median',np.median(arr,0).round(6),
          'p95',np.percentile(arr,95,axis=0).round(6),
          'recall',np.mean([[r[k]['tp']/r[k]['total'] for k in ('base','prior','after')]
                            for r in rows],axis=0).round(6))
    return arr


def family(r):
    a = r['metrics']
    assert a['truth']['rmse']==0 and a['truth']['tp']==a['truth']['total']
    assert len({v['total'] for v in a.values()})==1
    assert (r['action']=='shift')==('selected' in a)==('selected' in r['full'])
    assert r['action']==r['again']
    if r['action']=='shift':
        assert r['error'] is not None and 0<=r['error']<=1e-6
        assert a['base']['reverse']['deep']==1
        assert np.isclose(a['selected']['rmse'],r['full']['selected'],rtol=0,atol=1e-9)
    return dict(**a,after=a.get('selected',a['base']))


def report(data,tag):
    subset = [r for p,r in data.items() if p.parent.name==tag]
    rows = [family(r) for r in subset]
    chosen = [r for r in rows if 'selected' in r]
    bad = Counter()
    for r in chosen:
        bad.update(failures(r['after']))
        if r['after']['rmse']>r['base']['rmse']+1e-9:
            bad['rmse'] += 1
    bad['full'] = sum(r['full'].get('selected',0)>r['full']['base']+1e-9 for r in subset)
    deep = [r for r in rows if failures(r['truth'])]
    print(tag,len(rows),dict(Counter(r['action'] for r in subset)),
          'fail',dict(bad),'reference failures',len(deep),'selected',sum('selected' in r for r in deep))
    arr = summarize(rows)
    if chosen:
        summarize(chosen)
    return len(chosen)>=8 and not sum(bad.values()) and arr[:,2].mean()<min(arr[:,:2].mean(0))


def check():
    data = verify(OUT,176)
    prev = verify(PREV,112,'da3275ccd96e6972c7a369da1392bf13397d54b8b6911e85bcb2cdfce112fc18')
    assert set(map(str,data.keys()-prev.keys()))=={f'{tag}/{k}-{i}-{h}.json'
        for tag in ('mild','large') for k in range(2) for i in range(8) for h in (.49,.56)}
    old = [family(data[p]) for p in prev]
    assert all(r['base']['reverse']==prev[p]['metrics']['base']['reverse'] for p,r in zip(prev,old))
    false = sum('selected' in r for r in old)
    print('near reference',len(old),'selected',false,'max frame',max(r['error'] or 0. for r in data.values()))
    outcomes = [report(data,t) for t in ('mild','large')]
    return not false and all(outcomes)


if __name__=='__main__' and __debug__:
    print('pass',check())
