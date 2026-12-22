"""Independent phase, count and acceptance checks for E062."""
import numpy as np
from .test_cross_rim_t017 import OUT,SOURCE,seal,guard,read
from .check_selective_rim_t017 import reference


def validate(b,r):
    assert b['veto'] and r['before']==b['geometry'] and b['final']==r['old']
    phases = {q['phase'] for q in b['trials'] if q['veto']}
    assert len(phases)==1
    phase = phases.pop()
    s = r['info']
    groups = s['groups']
    for g,(seed,angle) in zip(groups,((4105,phase),(6201,phase-7.5),(6202,phase+7.5)),strict=True):
        assert g['seed']==seed and g['angle']==angle and 0<=g['n']<=2048
        ranks = [v['rank'] for v in g['support']]
        assert ranks==sorted(set(ranks)) and set(ranks)<={0,1,2}
        for v in g['support']:
            assert g['n']>=1024 and len(v['shared'])==2
            for j,part in enumerate(v['shared']):
                a,c = part['target'],part['winner']
                assert 50<=part['n']<=min(a['valid'],c['valid'])<=g['n']-512*j
                assert 18<=c['contact']<=part['n'] and c['deep']==0 and a['score']<.98*c['score']
    assert groups[0]['support']==[{k:q[k] for k in ('rank','score','shared')} for q in b['trials'] if q['veto']]
    if not all(g['support'] for g in groups):
        reason = 'missing'
    elif s['spread']>.5:
        reason = 'spread'
    else:
        ok = (s['motion']<=6 and s['angle']<=12 and s['count']>=18 and s['contact']>=100
              and s['depth']==s['suspected']==s['unresolved']==0)
        reason = 'accepted' if ok else 'geometry'
    assert reason==s['reason'] and 0<=r['after']<np.inf
    if reason!='accepted':
        assert r['after']==r['old'] and r['before']==r['result']
    else:
        assert r['result']['contact_mm2']==s['contact']==s['count']*140/320
        assert r['result']['depth_mm']==r['result']['suspected_mm2']==0
    return reason


def check():
    guard()
    meta = seal(OUT)
    assert meta['n']==1 and meta==read(OUT/'done.json')
    for p in OUT.glob('*/*.json'):
        _,b,_ = reference(SOURCE/p.relative_to(OUT))
        r = read(p)
        print(meta,validate(b,r),[len(g['support']) for g in r['info']['groups']],
              r['old'],r['after'],r['result']['contact_mm2'])
        return r['after']<=5<r['old'] and r['result']['contact_mm2']>r['before']['contact_mm2']


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('advance',check())
