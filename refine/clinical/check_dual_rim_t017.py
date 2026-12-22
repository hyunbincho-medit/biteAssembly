"""E057 accounting with a separate decision on the unseen crops."""
from unittest.mock import patch
from collections import Counter
from . import check_rim_t017 as checks
from .test_dual_rim_t017 import SOURCE, OUT, FRESH, guard, read, seal


def check():
    guard()
    with patch.object(checks,'OUT',OUT):
        ok = checks.check()
    for path in OUT.glob('*/*.json'):
        row = read(path)
        a,b = (read(p/path.relative_to(OUT)) for p in (checks.OUT,SOURCE))
        assert max(a['allowed'],b['allowed'])<=row['allowed']<=a['allowed']+b['allowed']
    meta = seal(FRESH)
    assert meta==read(FRESH/'done.json') and meta['n']==48
    print(meta)
    total = Counter()
    for amp in (.35,1.25):
        counts = Counter()
        for period in (3.25,3.75,4.25):
            guard()
            for i in range(8):
                r = read(FRESH/f'{period}-{amp}'/f'{i}.json')
                assert 0<=r['false']<=r['lift']==r['valid']<=320
                assert 0<=r['allowed']<=r['loss']<=320-r['valid']
                counts.update(r)
                counts['all']+=int(r['allowed']==r['loss']>0)
                counts['affected']+=int(r['loss']>0)
        total.update(counts)
        print(amp,dict(counts))
    ok &= total['all']*2>=total['affected']>0 and total['false']==0
    print('combined advance',ok)
    return ok


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    check()
