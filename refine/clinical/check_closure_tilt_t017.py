"""E084. Paired comparison on both evaluation samples, stratified by perturbation."""
from collections import Counter
import numpy as np
from .test_closure_tilt_t017 import OUT,HEIGHTS
from .check_closure_relief_t017 import verify,failures,summarize


def check():
    data = verify(OUT,96)
    tags = ('neutral','tilt','lateral')
    assert set(map(str,data))=={f'{t}/{k}-{i}-{h}.json' for t in tags
                               for k in range(2) for i in range(8) for h in HEIGHTS}
    ok = True
    for t in tags:
        rows,full = [],[]
        rejected,actions = Counter(),Counter()
        errors = []
        for path,z in data.items():
            if path.parent.name!=t:
                continue
            a,b = z['metrics'],z['full']
            assert a.keys()==b.keys() and len({r['total'] for r in a.values()})==1
            assert a['truth']['rmse']==b['truth']==0
            actions[z['action']] += 1
            assert ('selected' in a)==(z['action']=='shift')
            if z['again']!=z['action']:
                rejected['action'] += 1
            if 'selected' in a:
                assert a['base']['reverse']['deep']==1
                errors.append(z['error'])
                rejected.update(failures(a['selected']))
                if a['selected']['rmse']>a['base']['rmse']+1e-9 or b['selected']>b['base']+1e-9:
                    rejected['worse'] += 1
            rows.append(dict(**a,after=a.get('selected',a['base'])))
            full.append([b['base'],b['prior'],b.get('selected',b['base'])])
        print(t,dict(actions),dict(rejected),'max frame',max(errors,default=0.))
        near = summarize(rows)
        print('full mean',np.mean(full,axis=0).round(6))
        ok &= not rejected and max(errors,default=0.)<=1.e-6
        if t=='neutral':
            ok &= not errors
        else:
            ok &= len(errors)>=6 and all(v[2]<min(v[:2]) for v in
                                         [np.mean(x,axis=0) for x in (near,full)])
    return bool(ok)


if __name__=='__main__' and __debug__:
    print('pass',check())
