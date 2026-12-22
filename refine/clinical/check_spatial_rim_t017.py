"""E064 independent regional gate and negative controls."""
from collections import Counter
from .test_spatial_rim_t017 import OUT,PREV,guard,read,seal
from .check_selective_rim_t017 import reference


def validate(b,r):
    info = r['info']
    pos = neg = yes = false = 0
    for t,s in zip(b['trials'],info['records'],strict=True):
        assert (t['phase'],t['rank'])==(s['phase'],s['rank'])
        rows = s['rows']
        assert len(rows) in (0,4) and sum(z['n'] for z in rows)<=8192
        ok = len(rows)==4
        for z in rows:
            assert 0<=z['contact']<=z['n'] and 0<=z['deep']<=z['n']
            assert 0<=z['old']<=1.000001 and 0<=z['new']<=1.000001
            ok &= z['deep']==0 and z['contact']>=18 and z['n']>=50 and .98*z['new']>z['old']
        assert ok==s['ok']
        if t['veto']:
            pos+=1
            yes+=ok
        else:
            neg+=1
            false+=ok
    if pos==yes==1:
        a = info['stats']
        assert a['contact_mm2']==info['count']*140/320
        safe = (info['angle']<=12 and info['motion']<=6 and info['count']>=18 and
                a['contact_mm2']>=100 and a['depth_mm']==a['suspected_mm2']==info['missing']==0)
        assert info['reason']==('accepted' if safe else 'geometry')
    else:
        assert info['reason']=='unsupported'
    if info['reason']=='accepted':
        assert r['stats']==info['stats']
    else:
        assert b['final']==r['after'] and r['stats']==b['geometry']
    return Counter(pos=pos,neg=neg,yes=yes,false=false,hit=int(yes>0))


def check():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json') and meta['n']==10
    counts = Counter()
    passed = []
    for p in PREV.glob('*/*.json'):
        guard()
        a,b,_ = reference(p)
        r = read(OUT/p.relative_to(PREV))
        c = validate(b,r)
        if read(p)['action']=='rollback':
            assert c['pos']==1
            print('single',c,r['info']['reason'],r['after'],r['stats']['contact_mm2'])
            passed.append(not c['false'] and r['after']<=5<b['final'] and
                          r['stats']['contact_mm2']>b['geometry']['contact_mm2'] and
                          not r['stats']['suspected_mm2'])
        else:
            assert c['pos']>=2
            counts.update(c)
    print(meta,'multiple',counts)
    return passed==[True] and counts['false']==0 and counts['hit']>=5


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('advance',check())
