"""Independent decision and error accounting for E045."""
from collections import Counter
import json
import numpy as np
from .test_replace_t017 import OUT, PREV, REFERENCE, seal, guard


def verify_replacement(row):
    assert row['action'] in ('replace','rollback')
    if row['reason']=='insufficient':
        assert row['action']=='rollback' and 'stats' not in row
        return False
    idx,dist = row['index'],row['distances']
    assert 0<=idx<7 and len(dist)==7 and dist[idx]<1.e-8
    assert all(0<=x<np.inf for x in dist)
    scores = [s['score'] for s in row['stats']]
    assert len(scores)==7 and scores[idx]==max(scores)
    ok = dist[0]>=2 and scores.count(scores[idx])==1
    if ok:
        for key in ('stats','remaining'):
            v = row[key]
            assert len(v)==7 and all(0<=s['score']<=1.000001 for s in v)
            best = v[idx]
            ok = (best['valid']>=50 and best['contact']>=18 and best['deep']==0
                  and max(s['score'] for s,d in zip(v,dist) if d>=2)<.98*best['score'])
            if not ok:
                break
    if ok:
        ok = (0<=row['angle']<=12 and 0<=row['motion']<=6 and row['count']>=18
              and row['valid']>=row['before'] and row['contact']>=100
              and row['suspected']==0 and row['depth']==0)
        assert row['reason']==('separated' if ok else 'geometry')
    else:
        assert row['reason']=='ambiguous'
    assert ok==(row['action']=='replace')
    return ok


def eligible():
    guard()
    assert seal(PREV)==dict(n=34,sha256=REFERENCE)
    assert seal(OUT)==json.loads((OUT/'done.json').read_text()) and seal(OUT)['n']==34
    results = {False:[],True:[]}
    counts = Counter()
    for p in PREV.glob('*/*.json'):
        guard()
        ref = json.loads(p.read_text())
        r = json.loads((OUT/p.relative_to(PREV)).read_text())
        x,y = ref['old'],r['after']
        assert 0<=y<np.inf
        if ref['keep']:
            assert r==dict(action='keep',after=ref['new'])
        elif not verify_replacement(r):
            assert x==y
        counts[r['action']]+=1
        results[p.parent.name[0].isdigit()].append([x>5>=y,x<=5<y,y-x>=.5,y>x,y>5,y-x])
    passed = True
    print(counts,seal(OUT))
    for fresh,values in results.items():
        a = np.array(values)
        assert len(a)==(12 if fresh else 22)
        wins,bad,tail,worse,over = a[:,:5].sum(0).astype(int)
        print('fresh' if fresh else 'surface',wins,bad,tail,worse,over,a[:,-1].mean())
        passed = passed and wins>=(2 if fresh else 16) and bad==tail==0
    return bool(passed)


if __name__=='__main__':
    print('advance',eligible())
