"""E087/088. Compare the outer bound and witnesses to archived probes."""
from collections import Counter
import numpy as np
from .test_rim_cone_t017 import OUT,PREV,REF
from .test_forward_feature_t017 import PRIOR,REF as H,SOURCE
from .check_relieve_t017 import verify


def check():
    old = verify(SOURCE,158,'ffcdc62700f02a8d80d7ac03dc5506ea24add8ee88d18717854f47f77aeffbe9')
    prior = verify(PRIOR,24,H)
    samples = verify(PREV,24,REF)
    rows = verify(OUT,24)
    assert samples.keys()==rows.keys()==prior.keys()
    pts = mismatch = 0
    counts,kept = Counter(),Counter()
    times = []
    for k,r in rows.items():
        a,b = samples[k]['first'],samples[k]['second']
        assert a['peak']==old[k]['metrics']['selected']['forward']
        assert b['peak']==prior[k]['independent']
        for item in a,b:
            assert (item['peak']>.5)==bool(item['count'])
            if item['count']:
                assert item['count']==item['rim']==item['vertex']==item['oblique']
                assert item['near']==item['switched']==0
                pts += item['count']
        x,y = r['original'],r['changed']
        for d in x,y:
            assert d['tested']>0 and 0<=d['hits']<=3*d['cells']
            assert (d['depth']>.5)==bool(d['hits']) and 0<=d['depth']<=2.00001
        mismatch += bool(x['cells'])!=bool(y['cells'])
        alarm = a['count']+b['count']>0
        counts[alarm,bool(x['cells']),bool(x['hits'])] += 1
        if not x['cells']:
            kept[k.parent.name] += 1
        times.append(r['seconds'])
    print('points',pts,'sample/bound/witness',dict(counts),'frame',mismatch,'kept',dict(kept),
          'time median/p95',np.percentile(times,[50,95]))
    assert pts==19 and sum(v for (a,b,c),v in counts.items() if a)==8
    return not mismatch and all(not a or b for a,b,c in counts) and min(kept['new_tilt'],kept['new_lateral'])>=6


if __name__=='__main__' and __debug__:
    print('pass',check())
