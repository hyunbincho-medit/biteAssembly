"""Independent coverage, geometry and paired aggregate checks for E051."""
from collections import Counter
import numpy as np
from .test_consensus_t017 import FIRST,SECOND,OUT,guard,seal,read


def verify():
    guard()
    assert seal(FIRST)==dict(n=93,sha256='7a470b2600c47261bbdd47314b67e22da3b8f880a6fb55c0336a9992a862761a')
    assert seal(SECOND)==dict(n=236,sha256='235f4b2a535532ba526bf4d952d3751c814f8300c7f339abb9189416a4ddb1e6')
    meta = seal(OUT)
    assert meta==read(OUT/'done.json')
    remaining = set(OUT.glob('*/*.json'))
    reasons = Counter()
    limits = Counter()
    deltas,coverage,contacts,spreads = [],[],[],[]
    for root in (FIRST,SECOND):
        guard()
        for p in root.glob('*/*.json'):
            data = read(p)
            v = data.get('review',data)
            if not v.get('veto'):
                continue
            name = p.parent.name+'-'+p.stem if root==FIRST else p.stem+'-'+p.parent.name
            path = OUT/root.name/(name+'.json')
            remaining.remove(path)
            r = read(path)
            assert r['old']==v['final'] and 0<=r['after']<np.inf
            phases = {t['phase'] for t in v['trials'] if t['veto']}
            if phases!={0,15}:
                reason = 'single'
            elif r['spread']>.5:
                reason = 'spread'
            else:
                fails = dict(angle=r['angle']>12,motion=r['motion']>6,contact=r['contact']<100,
                             count=r['count']<18,valid=r['valid']<r['before'],
                             penetration=r['depth']!=0 or r['suspected']!=0)
                limits.update(k for k,b in fails.items() if b)
                reason = 'geometry' if any(fails.values()) else 'accepted'
                spreads.append(r['spread'])
                coverage.append(r['valid']-r['before'])
                contacts.append(r['contact'])
            assert r['reason']==reason
            if reason!='accepted':
                assert r['old']==r['after']
            deltas.append(r['after']-r['old'])
            reasons[reason]+=1
    assert not remaining and len(deltas)==meta['n']
    print(meta,reasons,limits,'delta_mean',np.mean(deltas),'worse',sum(x>0 for x in deltas))
    if coverage:
        print('valid_delta',min(coverage),max(coverage),'area',min(contacts),max(contacts),'spread_max',max(spreads))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    verify()
