"""E073. Check support, conservation and invariance including oblique signals."""
from .test_aligned_depth_t017 import guard,seal,read,OUT


def check():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json') and meta['n']==67
    print(meta)
    ok = True
    for group,n in [('failure',24),('first',31),('fresh',12)]:
        rows = [read(p) for p in (OUT/group).glob('*.json')]
        assert len(rows)==n
        chosen = [r for r in rows if r['accepted']]
        errors = frame = oblique = 0
        peak = 0.
        sizes = [0,0]
        for r in chosen:
            a,b = r['first'],r['second']
            assert r['apex'] is not None and 0<=a['deep']+a['oblique']<=a['valid']
            label = r['apex']>.5
            sizes[int(label)] += 1
            errors += label!=bool(a['deep'])
            frame += any(a[k]!=b[k] for k in ('deep','oblique'))
            peak = max(peak,abs(a['depth']-b['depth']))
            oblique += a['oblique']
        print(group,len(chosen),sizes,'errors',errors,'frame',frame,peak,'oblique',oblique)
        ok &= not errors and not frame and peak<=1.e-6 and min(sizes)>=3
        if group!='fresh':
            assert len(chosen)==n
        else:
            for h,positive in [(.3,False),(1.,True)]:
                matches = [read(p) for p in (OUT/group).glob(f'*-{h}.json')]
                assert len(matches)==6
                ok &= sum(r['accepted'] and (r['apex']>.5)==positive for r in matches)>=3
    return ok


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('pass',check())
