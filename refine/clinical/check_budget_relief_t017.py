"""E082. Count novel and retained proposals separately, including rejected sets."""
from collections import Counter
from pathlib import Path
import numpy as np
from .test_budget_relief_t017 import OUT,DENSE,NEW,HEIGHTS
from .check_relieve_t017 import verify,failures,summarize


def check():
    data = verify(OUT,112)
    prev = verify(DENSE,48,'3495287279936fc2992656ecd009d9e16fd166481fb478b7381532473b777a74')
    ok = True
    for group,hs in [('replay',HEIGHTS),('fresh',NEW[2]),('double',NEW[2][-1:])]:
        rows = {p.name:r for p,r in data.items() if p.parent.name==group}
        assert set(rows)=={f'{k}-{i}-{h}.json' for k in range(2) for i in range(8) for h in hs}
        extra = []
        errors = Counter()
        diff = []
        counts = Counter()
        maxerror = 0
        for name,r in rows.items():
            k,key = name.split('-',1)
            if group=='replay':
                assert prev[Path(k)/key]['now']==r['old']
            a = r['metrics']
            positive = not name.endswith('-'+str(hs[0])+'.json') and group!='double'
            if group!='double':
                assert (a['base']['apex']>.5)==positive
            if positive:
                counts[r['action']] += 1
            new = r['action']=='budget'
            assert r['old']==('review' if new else r['action'])
            assert ('selected' in a)==(r['action'] in ('budget','contact','twist'))
            if r['action']!=r['again']:
                errors['action'] += 1
            if 'selected' in a:
                z = a['selected']
                assert z['total']==a['base']['total']
                errors.update(failures(z))
                if not positive or a['base']['reverse']['deep']!=1:
                    errors['unexpected'] += 1
                if r['error'] is None or r['error']>1e-6:
                    errors['frame'] += 1
                maxerror = max(maxerror,r['error'] or 0.)
                if max(r['full'],z['rmse'])>.45 or r['drift']>.4:
                    errors['rmse'] += 1
                if new:
                    extra.append(a)
            if positive:
                diff.append((z['rmse']-a['base']['rmse']) if new else 0.)
        if extra:
            summarize(extra,('base','selected'))
        print(group,dict(counts),'extra',len(extra),'errors',dict(errors),'frame',maxerror,
              'mean penalty',np.mean(diff) if diff else None)
        ok &= not errors and (group=='double' or (len(extra)>=2 and len(diff)==32))
    return ok


if __name__=='__main__' and __debug__:
    print('pass',check())
