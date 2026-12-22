"""E092. Merge by exact synthetic panel keys and check both sampling layers."""
from collections import Counter
from pathlib import Path
from .check_rim_envelope_t017 import verify,summarize,paired
from .test_rim_fallback_t017 import OUT,PREV,REF,eligible


def check():
    src = verify(PREV,216,REF)
    data = verify(OUT,24)
    assert data.keys()=={k for k,r in src.items() if isinstance(r,dict) and eligible(r)}
    valid = True
    for mode in ('full','cut'):
        merged,old = {},{}
        actions = Counter()
        for p,r in src.items():
            if not p.parent.name.startswith(mode+'_'):
                continue
            k = Path('new_'+p.parent.name.split('_')[1])/p.name
            c = r['control']
            a = data.get(p,r)
            if p in data:
                actions[k.parent.name,a['action']] += 1
                assert a['action'] in ('rim',c['action'])
                if a['action']!='rim':
                    assert a['metrics']==c['metrics']['shift'] and a['full']==c['full']['shift']
                    assert a['error'] is not None
                    a = dict(a,action='fit',again='fit' if a['again']==a['action'] else 'mismatch')
            if 'metrics' in a:
                valid &= not (a['cone']['cells'] or a['flipped']['cells'])
            merged[k] = dict(a,control=c)
            old[k] = {z:dict(base=c[z]['base'],selected=c[z]['shift']) for z in ('metrics','full')}
        assert len(merged)==96
        print(mode,dict(actions))
        valid &= summarize(merged,old)
        for group in ('new_tilt','new_lateral'):
            paired(merged,group)
    return bool(valid)


if __name__=='__main__' and __debug__:
    print('pass',check())
