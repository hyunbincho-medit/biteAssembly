"""E086. Rebuild node vetoes and compare to two disjoint sample draws."""
from collections import Counter
import numpy as np
from .test_face_audit_t017 import OUT,SOURCE
from .check_relieve_t017 import verify


def blocked(report):
    assert len(report['nodes'])==len(report['peak'])==4
    for (valid,deep,side),x in zip(report['nodes'],report['peak']):
        assert 0<=side<=deep<=valid<=report['faces']
        assert (x>.5)==bool(deep) and 0<=x<=2.00001
    return min(v[0] for v in report['nodes'])==0 or max(report['peak'])>.5


def check():
    old = verify(SOURCE,158,'ffcdc62700f02a8d80d7ac03dc5506ea24add8ee88d18717854f47f77aeffbe9')
    data = verify(OUT,24)
    assert set(data)=={p for p,r in old.items() if p.parent.name.startswith('new_') and 'selected' in r['metrics']}
    conf,kept = Counter(),Counter()
    mismatch = side = center = 0
    worst = 0.
    for p,r in data.items():
        a,b = r['report'],r['changed']
        deny = blocked(a)
        mismatch += int(deny!=blocked(b) or a['nodes']!=b['nodes'] or a['faces']!=b['faces'])
        worst = max(worst,max(abs(x-y) for x,y in zip(a['peak'],b['peak'])))
        assert all(0<=r[k]<=2.00001 for k in ('independent','base'))
        first = old[p]['metrics']['selected']['forward']>.5
        second = r['independent']>.5
        conf[first,second,deny] += 1
        center += int(a['peak'][0]>.5)
        side += int(deny and all(d==s for _,d,s in a['nodes']))
        if not deny:
            kept[p.parent.name] += 1
    print('4096 / 16384 / veto',dict(conf),'kept',dict(kept),'centroid',center,
          'only oblique or invalid',side,'frame',mismatch,worst)
    assert sum(v for (a,b,c),v in conf.items() if a)==5
    return (not mismatch and worst<=1e-6 and all(kept[k]>=6 for k in ('new_tilt','new_lateral'))
            and all(not (a or b) or c for a,b,c in conf))


if __name__=='__main__' and __debug__:
    print('pass',check())
