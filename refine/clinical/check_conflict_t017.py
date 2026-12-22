"""Account for every eligible rejection independently of E047 generation."""
from collections import Counter
import numpy as np
from .test_conflict_t017 import OUT,SOURCE,FIRST,REFERENCE,fresh,guard,seal
from .check_partial_t017 import pairs,read,summary
from .test_partial_t017 import SOURCE as DISTORT,MODES
from .check_replicate_t017 import accepted
from .check_replace_t017 import verify_replacement


def panels():
    assert seal(SOURCE)==dict(n=360,sha256=FIRST)
    assert seal(fresh.OUT)==dict(n=432,sha256=REFERENCE)
    for group,src in [('surface',SOURCE),('fresh',fresh.OUT),('distort',DISTORT)]:
        guard()
        for p in src.glob('*/*.json'):
            row = read(p)
            if 'old' in row:
                yield group,p.parent.name+'-'+p.stem,row
    for mode,key,_,row in pairs():
        yield mode,key,row


def verify():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json')
    files = set(OUT.glob('*/*.json'))
    groups = {k:[] for k in ('surface','fresh','distort',*MODES)}
    for group,key,row in panels():
        guard()
        t = row.get('vote',row)
        base = t.get('first',t)
        if accepted(base) or not base['rivals'] or base['margin']:
            continue
        assert base['reason']=='conflict'
        path = OUT/group/(key+'.json')
        files.remove(path)
        r = read(path)
        assert not accepted(r['vote']) and all(x==base[k] for k,x in r['vote'].items())
        assert [r['old'],r['new']]==[row['old'],row['new']]
        if 'after' in row:
            assert row['after']==r['old']
        assert 0<=r['after']<np.inf
        if not verify_replacement(r):
            assert r['after']==r['old']
        groups[group].append(r)
    assert not files
    print(meta)
    ok,rescue = True,0
    for name,rows in groups.items():
        if not rows:
            print(name,0)
            continue
        a,z = np.array([(r['old'],r['after']) for r in rows]).T
        stats = summary(a,z,a)
        diff = float(np.mean(z-a))
        print(name,Counter(r['reason'] for r in rows),stats,'delta',round(diff,6),'any_worse',int((z>a).sum()))
        ok &= stats['new']==stats['worse']==0 and diff<=0.
        rescue += stats['rescued']
    print('advance',ok and rescue>0)
    return ok and rescue>0


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    verify()
