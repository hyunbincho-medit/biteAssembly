"""E085. Reconstruct denominators from the full E083/E084 archives."""
from collections import Counter
import numpy as np
from .test_quartile_relief_t017 import OUT,flat,tilt
from .check_relieve_t017 import verify,failures


def check():
    data = verify(OUT,158)
    previous = {}
    for path,n,h in [(flat.OUT,176,'30107136e521a4ba391a53f173e51ccee83f4bd8c0cffabe7aef7ffa124f2bf8'),
                      (tilt.OUT,96,'ffa620fdfb7de7f3e092fd417ad605b694fd13e23e3d4b7b84d19170f5302bac')]:
        archive = verify(path,n,h)
        previous.update({p:r for p,r in archive.items() if r['action']=='reverse'})
    assert len(previous)==62
    assert set(map(str,data.keys()-previous.keys()))=={f'new_{t}/{k}-{i}-{h}.json'
        for t in ('neutral','tilt','lateral') for k in range(2) for i in range(8) for h in (.5,.57)}
    ok = True
    count = 0
    for tag in ('mild','large','tilt','lateral','new_neutral','new_tilt','new_lateral'):
        rows = [(p,r) for p,r in data.items() if p.parent.name==tag]
        actions = Counter()
        reasons = Counter()
        negative = Counter()
        near,full,frames = [],[],[]
        for p,r in rows:
            a,b = r['metrics'],r['full']
            act = r['action']
            actions[act] += 1
            picked = act in ('shift','quartile')
            assert picked==('selected' in a)==('selected' in b)
            assert len({m['total'] for m in a.values()})==1
            if p in previous:
                assert act in ('reverse','quartile')
                for k in ('base','truth','prior'):
                    assert previous[p]['metrics'][k]==a[k] and previous[p]['full'][k]==b[k]
            if act in ('reverse','quartile'):
                z = r['screen'][0]
                assert z['deep'] or z['oblique'] or not z['valid']
                negative[(bool(z['deep']),bool(z['oblique']))] += 1
            if act!=r['again']:
                reasons['action'] += 1
            if picked:
                assert a['base']['reverse']['deep']==1
                reasons.update(failures(a['selected']))
                if act=='quartile':
                    assert len(r['screen'])==4 and a['selected']['reverse']==r['screen'][1]
                if r['error'] is None or r['error']>1e-6:
                    reasons['frame'] += 1
                frames.append(r['error'] or 0.)
                if a['selected']['rmse']>a['base']['rmse']+1e-9 or b['selected']>b['base']+1e-9:
                    reasons['worse'] += 1
            key = 'selected' if picked else 'base'
            for out,x in [(near,{k:m['rmse'] for k,m in a.items()}),(full,b)]:
                out.append([x['base'],x['prior'],x[key if act!='quartile' else 'base'],x[key]])
        means = np.array([np.mean(x,axis=0) for x in (near,full)])
        print(tag,dict(actions),'failed',dict(reasons),'first deep/oblique',dict(negative),
              'frame',max(frames,default=0.))
        print('base E078 E083 E085',means.round(6))
        ok &= not reasons
        if tag=='tilt':
            ok &= actions['quartile']>=1
        if tag=='new_neutral':
            ok &= not frames
        elif tag.startswith('new_'):
            ok &= len(frames)>=6 and all(v[-1]<min(v[:2]) for v in means)
            count += actions['quartile']
    return ok and count>=2


if __name__=='__main__' and __debug__:
    print('pass',check())
