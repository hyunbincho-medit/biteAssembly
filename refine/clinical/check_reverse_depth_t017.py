"""E070. Verify provenance and check the cost of substituting another pose."""
import numpy as np
from .test_reverse_depth_t017 import OUT,PREV,guard,read,seal,accepted,missed


def consistent(pair):
    a,b = pair['screen'],pair['other']
    for r in (a,b):
        assert 0<=r['deep']<=r['valid'] and 0<=r['depth']<=2.000001
        assert bool(r['deep'])==(r['depth']>.5)
    assert 0<pair['seconds']<np.inf
    return bool(a['deep'])==bool(b['deep']) and abs(a['depth']-b['depth'])<=1.e-6


def check():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json') and meta['n']==32
    assert seal(PREV)['sha256']=='f2324b7d8c3a3956f124f627ae76cfc8b66af1ed48fb64f502a82cad81c84130'
    assert {p.relative_to(OUT) for p in OUT.glob('*/*.json')}=={p.relative_to(PREV) for p in PREV.glob('*/*.json')}
    print(meta)
    groups = {True:[],False:[]}
    for p in sorted(OUT.glob('*/*.json')):
        r = read(PREV/p.relative_to(OUT))
        z = read(p)
        assert z['accepted']==accepted(r)
        if accepted(r):
            groups[missed(r)].append((z,r))
    assert [len(g) for g in groups.values()]==[15,16]
    ok = True
    for label,rows in groups.items():
        for k in ('candidate','prior','old'):
            pairs = [z[k] for z,r in rows]
            flagged = sum(t['screen']['deep']>0 for t in pairs)
            bad = sum(not consistent(t) for t in pairs)
            ok &= bad==0 and (k!='candidate' or flagged==label*len(pairs))
            seconds = [t['seconds'] for t in pairs]
            print('missed',label,k,'flags',flagged,'frame mismatches',bad,
                  'depth error',max(abs(t['screen']['depth']-t['other']['depth']) for t in pairs),
                  'zero contact',sum(r['selected' if k=='candidate' else k]['contact']==0 for z,r in rows),
                  'time mean p95',np.mean(seconds),np.percentile(seconds,95))
    return ok


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('pass',check())
