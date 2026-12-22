"""E060. Check extra rivals from their paired counts and scores."""
from .test_extend_rim_t017 import read,seal,guard,OUT,PREV
from .check_rim_rescue_t017 import FIRST,validate


def check():
    guard()
    assert seal(OUT)==read(OUT/'done.json')==dict(n=1,sha256='dcd876bb47ca43ccc2a2d5e3234f5d3fb0ac4f896b43777b440064210417d08a')
    for p in OUT.glob('*/*.json'):
        old = read(PREV/p.relative_to(OUT))
        assert old['info']['reason']=='single'
        t = read(FIRST/p.stem.split('-',1)[0]/(p.stem.split('-',1)[1]+'.json'))
        z = read(p)
        s,r = z['search'],z['rescue']
        assert {q['phase'] for q in t['trials'] if q['veto']}=={15-s['phase']}
        assert not s['tie'] or not s['extra']
        seen = set()
        for q in s['extra']:
            assert q['phase']==s['phase'] and q['rank'] in range(3,6) and q['rank'] not in seen
            seen.add(q['rank'])
            assert q['d']>=2 and len(q['shared'])==2
            ok = True
            for j,a in enumerate(q['shared']):
                b,c = a['target'],a['winner']
                assert 0<=c['contact']<=a['n']<=min(c['valid'],b['valid'])<=t['n']-512*j
                ok &= a['n']>=50 and c['contact']>=18 and not c['deep'] and b['score']<.98*c['score']
            assert ok==q['veto']
        t['trials']+=s['extra']
        print('extra',len(seen),'reason',validate(t,r),'before',old['after'],'after',r['after'])
        return (r['after']<=5<old['after'] and r['result']['contact_mm2']>r['before']['contact_mm2']
                and r['result']['suspected_mm2']==0)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('advance',check())
