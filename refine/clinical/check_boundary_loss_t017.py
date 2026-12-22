"""Independent paired counts, masks and E051 constraints for the three probes."""
from collections import Counter
from .test_boundary_loss_t017 import SOURCE,OUT,guard,read,seal


def verify():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json') and meta['n']==3
    total = Counter()
    for p in OUT.glob('*/*.json'):
        guard()
        r = read(p)
        ref = read(SOURCE/p.parent.name/p.name)
        assert ref['reason']=='geometry'
        assert (r['prior'],r['alt'],r['alt_contact'])==(ref['before'],ref['valid'],ref['count'])
        assert all(0<=v<=r['total']==320 for v in r.values())
        assert r['prior']-r['alt']==r['loss']-r['gain']
        assert r['recovered']<=r['loss'] and r['loss_outside']<=r['loss']
        assert r['full_contact']<=r['full_alt'] and r['full_deep']<=r['full_alt']
        total.update(r)
    print(meta,dict(total))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    verify()
