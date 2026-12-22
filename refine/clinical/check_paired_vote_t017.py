"""Check E045, E047 and E048 branches, pairing and losses for E049."""
from collections import Counter
import numpy as np
from .test_paired_vote_t017 import guard,OUT,MODES,seal
from .test_partial_t017 import SOURCE,REFERENCE
from .check_partial_t017 import read,summary,errors
from .check_overlap_t017 import verify_info
from .check_replace_t017 import verify_replacement


def validate(r):
    a,b,c,_,z = errors(r)
    final = r['final']
    assert np.isfinite(final) and final>=0
    vote = r.get('vote',{}).get('first',{})
    assert ('conflict' in r)==(vote.get('reason')=='conflict')
    if 'conflict' in r:
        details = r['conflict']
        assert r['action']=='rejected' and z==a
        changed = verify_replacement(details)
        assert changed==('shared' in r)
        ok = changed and all(t['n']>=50 and t['winner']['contact']>=18 and not t['winner']['deep']
                             and t['winner']['score']*.98>t['target']['score'] for t in r['shared'])
        assert r['paired']==('replace' if ok else 'rollback')
        if ok:
            assert r['geometry'][1]['contact_mm2']==details['contact']
        else:
            assert final==a
    elif r['action']=='replace':
        verify_info(r,dict(action=r['paired'],after=final,shared=r['shared']))
    else:
        assert 'shared' not in r and final==z
        assert r['paired']==('keep' if r['action']=='keep' else 'rollback')
    return a,c,z,final


def verify(root=OUT,modes=MODES):
    guard()
    assert seal(SOURCE)==REFERENCE
    meta = seal(root)
    assert meta['n']==31*len(modes) and meta==read(root/'done.json')
    refs = {p.parent.name+'-'+p.stem:read(p) for p in SOURCE.glob('*/*.json')
            if read(p)['stage']=='ranked'}
    ok,improved = True,False
    print(meta)
    for mode in modes:
        guard()
        rows = [read(root/mode/(k+'.json')) for k in refs]
        assert all((r['old'],r['new'])==(s['old'],s['new']) for r,s in zip(rows,refs.values()))
        a,c,b,z = np.array([validate(r) for r in rows]).T
        pen = sum(r['geometry'][1]['suspected_mm2']>r['geometry'][0]['suspected_mm2'] for r in rows)
        loss = sum(r['geometry'][1]['contact_mm2']<r['geometry'][0]['contact_mm2'] for r in rows)
        delta = float(np.mean(z-b))
        print(mode,Counter((r['action'],r['paired']) for r in rows),
              'pen_up',pen,'contact_down',loss,'delta',round(delta,6))
        s = summary(a,z,b)
        print('E041',summary(a,c,b),'E045',summary(a,b,b),'paired',s)
        fail = Counter((r['action'],r['paired'],r.get('reason'),r['vote']['first']['reason'])
                       for r in rows if r['final']>=r['old']+.5 or r['old']<=5<r['final']
                       or r['after']<=5<r['final'])
        print('failures',fail)
        ok &= not pen and delta<=0 and s['lost']==s['new']==s['worse']==0
        improved |= delta<0
    print('advance',ok and improved)
    return ok and improved


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    verify()
