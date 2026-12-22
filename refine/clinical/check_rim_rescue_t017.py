"""Independent E058 decision and paired outcome checks."""
from collections import Counter
import numpy as np
from .test_rim_rescue_t017 import OUT, guard, read, seal
from .test_consensus_t017 import FIRST


def validate(t,r):
    a,b,s = r['before'],r['result'],r['info']
    assert t['veto'] and t['geometry']==a and t['final']==r['old']
    assert 0<=r['after']<np.inf
    if len({z['phase'] for z in t['trials'] if z['veto']})<2:
        reason = 'single'
    elif s['spread']>.5:
        reason = 'spread'
    else:
        assert 0<=s['unresolved']<=s['loss']<=a['valid']==s['before']
        assert 0<=s['before']-s['loss']<=s['valid']<=320-s['loss']
        ok = (s['depth']==s['suspected']==s['unresolved']==0 and
              s['angle']<=12 and s['motion']<=6 and s['contact']>=100 and s['count']>=18)
        reason = 'accepted' if ok else 'geometry'
    assert reason==s['reason']
    if reason=='accepted':
        assert b['valid']==s['valid'] and b['contact_mm2']==s['contact']==s['count']*140/320
        assert b['suspected_mm2']==b['depth_mm']==0
    else:
        assert a==b and r['old']==r['after']
    return reason


def summarize(pairs,rows):
    a,b = np.array(pairs).T
    assert np.isfinite([a,b]).all()
    reasons = Counter(r['info']['reason'] for r in rows)
    def inc(k):
        return sum(r['result'][k]>r['before'][k] for r in rows)
    lost = sum(r['result']['contact_mm2']<r['before']['contact_mm2'] for r in rows)
    print('n',len(a),reasons,'mean median tail',
          [(round(v.mean(),6),round(np.median(v),6),int((v>5).sum())) for v in (a,b)],
          'worse',sum(b>a),'contact_down',lost,'contact_zero',
          [sum(r[k]['contact_mm2']==0 for r in rows) for k in ('before','result')],
          'pen_up',inc('suspected_mm2'),inc('depth_mm'))
    return bool((b<=a).all() and b.mean()<a.mean() and lost==inc('suspected_mm2')==inc('depth_mm')==0)


def check():
    guard()
    assert seal(OUT)==read(OUT/'done.json')==dict(n=4,sha256='a021d7c559a48edb207ff3c1b02f9ae258aaed722abf0a8c2636a7477d93e0b2')
    assert seal(FIRST)==read(FIRST/'done.json')==dict(n=93,sha256='7a470b2600c47261bbdd47314b67e22da3b8f880a6fb55c0336a9992a862761a')
    pairs,rows = [],[]
    for path in sorted((FIRST/'negative').glob('*.json')):
        guard()
        t = read(path)
        value = t['final']
        if t['veto']:
            r = read(OUT/FIRST.name/('negative-'+path.name))
            validate(t,r)
            rows.append(r)
            value = r['after']
        pairs.append((t['final'],value))
    assert len(pairs)==31 and len(rows)==4
    return summarize(pairs,rows)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('advance',check())
