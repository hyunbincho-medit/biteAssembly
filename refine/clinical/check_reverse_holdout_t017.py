"""E071. Check the complete panel, including all bypasses."""
from collections import Counter
from .test_reverse_holdout_t017 import (OUT,SOURCE,HEIGHTS,SITES,read,seal,guard,
                                         consistent,accepted,missed)


def check():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json') and meta['n']==24
    keys = [p.stem for p in (SOURCE/'negative').glob('*.json') if read(p)['reuse']['info']['action']!='keep']
    expected = {OUT/k/f'{i}-{h}.json' for k in keys for i in range(len(SITES)) for h in HEIGHTS}
    assert set(OUT.glob('*/*.json'))==expected
    print(meta)
    ok,actions = True,set()
    for h in HEIGHTS:
        rows = [read(p) for p in sorted(expected) if p.name.endswith(f'-{h}.json')]
        chosen = [r for r in rows if accepted(r)]
        actions.update(r['info']['action'] for r in chosen)
        assert all(r['selected']['forward']==0 and r['selected']['apex'] is not None for r in chosen)
        bad = sum(not consistent(r['reverse']) for r in chosen)
        flags = sum(r['reverse']['screen']['deep']>0 for r in chosen)
        fn = sum(missed(r) and not r['reverse']['screen']['deep'] for r in chosen)
        print(h,Counter(r['base'] for r in rows),Counter(r['info']['action'] for r in rows if 'info' in r),
              'deep',sum(map(missed,chosen)),'flags',flags,'fn',fn,'frame',bad)
        ok &= len(chosen)>=3 and not fn and not bad and (h!=HEIGHTS[0] or not flags)
        if h==HEIGHTS[1]:
            ok &= sum(map(missed,chosen))>=3
    return ok and actions=={'regions','consensus'}


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('pass',check())
