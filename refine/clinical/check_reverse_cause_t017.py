"""E072. Distinguish displaced surface support from the planted defect."""
import numpy as np
from .test_reverse_cause_t017 import OUT,PREV,guard,read,seal,HEIGHTS


def check():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json') and meta['n']==24
    assert {p.relative_to(OUT) for p in OUT.glob('*/*.json')}=={p.relative_to(PREV) for p in PREV.glob('*/*.json')}
    print(meta)
    for h in HEIGHTS:
        rows = [read(p) for p in OUT.glob(f'*/*-{h}.json')]
        assert len(rows)==12
        print(h,'flagged',sum(bool(r['points']) for r in rows),
              'without spike',sum(bool(r['control']['deep']) for r in rows),
              'same count',sum(len(r['points'])==r['control']['deep'] for r in rows))
        for near in (False,True):
            points = [t for r in rows for t in r['points'] if (t['offset']<=1)==near]
            if not points:
                continue
            print('near',near,len(points),'outside',sum(t['outside'] for t in points),
                  *[(k,np.round(np.percentile([t[k] for t in points],[0,50,100]),5))
                    for k in ('offset','cosine','distance','depth')])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    check()
