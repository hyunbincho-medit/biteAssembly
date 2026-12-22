"""E080. Test the full sampler and GT isolation on paired synthetic probes."""
from collections import Counter
import numpy as np
from .check_relieve_t017 import verify,failures
from .test_guarded_relief_t017 import OUT as SOURCE,HEIGHTS,SITES,SHAPES

OUT = SOURCE.parent.parent/'E080'/'dense1'


def check():
    prev = verify(SOURCE,112,'f80a8333fdc37d0d53962627dccd3394b165d15dbd5e8eb5eafed3ea3ef56bca')
    rows = verify(OUT,48)
    assert set(map(str,rows))=={f'{k}/{i}-{h}.json' for k in range(len(SHAPES))
                               for i in range(len(SITES)) for h in HEIGHTS}
    paired = Counter()
    changed, errors, mismatches = [], 0, 0
    for p,r in rows.items():
        old = prev[type(p)('fresh')/(p.parent.name+'-'+p.name)]
        assert r['previous']==old['action'] and r['deep']==old['metrics']['base']['reverse']['deep']
        assert r['same'] in (True,False)
        mismatches += not r['same']
        accept = r['now'] in ('contact','twist')
        assert accept==('dense' in r)
        if p.name.endswith('-0.34.json'):
            assert not accept
            continue
        paired[(r['previous'] in ('contact','twist'),accept)] += 1
        if accept:
            changed.append(r)
            d = r['dense']
            errors += int(bool(failures(d)) or r['after']>.45 or d['rmse']>.45 or r['deep']!=1)
        else:
            assert r['before']==r['after']
    print('strong transitions',dict(paired),'GT mismatch',mismatches,'errors',errors)
    if changed:
        print('n',len(changed),'before/after/dense/recall',np.mean([
            [r['before'],r['after'],r['dense']['rmse'],r['dense']['tp']/r['dense']['total']]
            for r in changed],axis=0))
    return sum(paired.values())==32 and len(changed)>=6 and not errors and not mismatches


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('pass',check())
