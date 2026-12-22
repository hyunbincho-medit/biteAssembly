"""Independent outcome accounting, with replacement and rollback checks."""
from collections import Counter
import json
import numpy as np
from .test_distort_t017 import OUT, PERIODS, guard, seal
from .check_rigid_vote_t017 import check
from .check_replace_t017 import verify_replacement
from .check_replicate_t017 import accepted


def errors(row):
    a,b,z = row['old'],row['new'],row['after']
    assert all(0<=x<np.inf for x in (a,b,z))
    if row['n']<50:
        assert row['action']=='sparse' and z==a
        return [a,b,a,a,a]
    vote = row['vote']
    base = accepted(vote['first'])
    assert base==(vote['extra'] is not None)
    rigid = base and check(vote['extra'])
    assert rigid==vote['keep']
    if base:
        assert rigid==vote['extra']['keep']
    if not base:
        assert row['action']=='rejected' and z==a
    elif rigid:
        assert row['action']=='keep' and z==b
    elif not verify_replacement(row):
        assert z==a
    return [a,b,b if base else a,b if rigid else a,z]


def verify():
    guard()
    meta = seal(OUT)
    assert meta['n']==576 and meta==json.loads((OUT/'done.json').read_text())
    print(meta)
    improved = False
    ok = True
    paired = Counter()
    for amp in (0.,.12):
        rows,actions,changes = [],Counter(),Counter()
        for period in PERIODS:
            for flip in (0,1):
                guard()
                d = OUT/f'{period}-{flip}-{amp}'
                for i in range(36):
                    row = json.loads((d/f'{i:02}.json').read_text())
                    key = period,flip,i
                    if row['stage']!='ranked':
                        assert set(row)=={'stage'}
                        actions[row['stage']]+=1
                        continue
                    actions['ranked/'+row['action']]+=1
                    paired[key]+=1
                    a,b,c,r,z = errors(row)
                    if row['action']=='replace':
                        changes[a>5>=z,a<=5<z,z>=a+.5,z>a,z>c]+=1
                    rows.append((a,b,c,r,z))
        print('offset',amp,actions,changes)
        assert sum(actions.values())==288
        if not rows:
            ok = False
            continue
        a,b,c,r,z = np.array(rows).T
        for name,x in zip(('E038','E041','E044','E045'),(b,c,r,z)):
            print(name,len(x),*[int(t.sum()) for t in ((a>5)&(x<=5),(a<=5)&(x>5),x>=a+.5,
                                                    x>a,x>5,(a>5)&(c<=5)&(x>5))],
                  np.mean(x-a),np.median(x-a))
        ok &= not np.any(((a>5)&(c<=5)&(z>5))|((a<=5)&(z>5))|(z>=a+.5))
        improved |= bool(np.any(((a<=5)&(c>5)&(z<=5))|((c>=a+.5)&(z<a+.5))))
    print('ranked in both',sum(v==2 for v in paired.values()),'advance',ok and improved)
    return ok and improved


if __name__=='__main__':
    verify()
