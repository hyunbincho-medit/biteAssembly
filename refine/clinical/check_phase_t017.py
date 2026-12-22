"""Independent E042 trial, completeness and outcome checks."""
from collections import Counter
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .test_phase_t017 import OUT, SOURCE, REFERENCE, seal, guard
from .phase_t017 import rotate


def check(vote):
    trials = vote['trials']
    assert len(trials)<=3
    scores = [t['initial'] for t in trials]
    assert scores==sorted(scores,reverse=True)
    assert all(0<=s<=1.000001 for s in scores)
    near,far = [],[]
    for t in trials:
        d,s = t['distance'],t['score']
        if d is None:
            assert s is None
            continue
        assert 0<=d<np.inf and 0<=s<=1.000001
        if d<2:
            near.append(d)
        else:
            far.append(s)
    assert near==vote['near'] and far==vote['rivals']
    safe = vote['valid']>=50 and vote['deep']==0 and vote['contact']>=18
    assert safe==vote['safe']
    if trials:
        assert safe and 0<=vote['polished']<=1.000001
    margin = bool(far) and all(s<.98*vote['polished'] for s in far)
    assert margin==vote['margin']
    assert (margin and bool(near))==vote['keep']==(vote['reason']=='keep')
    return vote['keep']


def verify(root=OUT):
    guard()
    assert seal(SOURCE)==dict(n=360,sha256=REFERENCE)
    assert seal(root)==json.loads((root/'done.json').read_text())
    counts = Counter()
    results = {}
    for path in SOURCE.glob('*/*.json'):
        guard()
        ref = json.loads(path.read_text())
        dest = root/path.relative_to(SOURCE)
        if ref['action']!='ranked':
            assert not dest.exists()
            continue
        row = json.loads(dest.read_text())
        a,b = row['votes']
        assert all(v==ref[k] for k,v in a.items() if k!='trials')
        assert all(a[k]==b[k] for k in ('score','valid','deep','contact','polished'))
        assert check(a)==row['base'] and check(b)==row['shift']
        assert row['both']==(row['base'] and row['shift'])
        old,new = row['old'],row['new']
        assert (old,new)==(ref['old'],ref['new'])
        counts[(a['reason'],b['reason'])]+=1
        for name in ('base','shift','both'):
            keep = row[name]
            after = new if keep else old
            results.setdefault(name,[]).append([keep,old>5>=after,old<=5<after,
                                                 after-old>=.5,after>old,after>5,
                                                 ref['keep'] and old>5>=new and not keep,
                                                 after-old])
    assert sum(counts.values())==seal(root)['n']==35
    print(counts)
    for k,v in results.items():
        x = np.array(v)
        print(k,x[:,:-1].sum(0).astype(int).tolist(),x[:,-1].mean())


def test_rotation():
    guard()
    for r in Rotation.random(10,random_state=42).as_matrix():
        axis = r[:,2]
        grid = np.array([[3.,0,0],[0,5.,0]])@r.T
        actual = rotate(grid,axis,15)
        expect = Rotation.from_rotvec(np.pi/12*axis).apply(grid)
        np.testing.assert_allclose(actual,expect,atol=1e-12)
        np.testing.assert_allclose(rotate(actual,axis,-15),grid,atol=1e-12)


if __name__=='__main__':
    test_rotation()
    verify()
