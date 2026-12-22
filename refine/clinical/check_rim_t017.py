"""Independent arc integration, rigid motion and classification checks."""
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from .test_rim_t017 import OUT, BASE, MODES, guard, read, seal
from .rim_t017 import direction


def check():
    guard()
    rng = np.random.default_rng(5501)
    # Uneven rectangle with one edge longer than the smoothing window.
    v = np.array([[0.,0.,0.],[4.,0.,0.],[4.,1.,0.],[4.,2.,0.],[0.,2.,0.]])
    i = np.arange(len(v))
    j = np.roll(i,-1)
    n = np.tile([0.,0.,1.],(len(i),1))
    edges = v[j]-v[i]
    length = np.linalg.norm(edges,axis=1)
    expected = []
    for k in i:
        value = np.zeros(3)
        for step in (1,-1):
            remain = 1.5
            t = k
            while remain>1.e-9:
                use = min(remain,length[t]*(.5 if t==k else 1))
                value += np.cross(edges[t],n[t])*use/length[t]
                remain -= use
                t = (t+step)%len(i)
        expected.append(value/3)
    for r in Rotation.random(12,random_state=rng).as_matrix():
        p = rng.permutation(i)
        u = v@r.T+10
        got = direction(i[p],j[p],u[i[p]],u[j[p]],n[p]@r.T)
        np.testing.assert_allclose(got,np.asarray(expected)[p]@r.T,atol=1.e-12,rtol=0)
    meta = seal(OUT)
    assert meta==read(OUT/'done.json') and meta['n']==18
    print(meta)
    ok = True
    for mode in MODES:
        guard()
        total = Counter()
        paths = list(BASE.glob('*/'+mode+'.json'))
        assert len(paths)==3
        for p in paths:
            row = read(OUT/p.relative_to(BASE))
            ref = read(p)
            assert 0<=row['allowed']<=row['loss']==ref['loss']
            assert 0<=row['false']<=row['lift']==ref['valid']
            wanted = mode in ('cut','oblique')
            ok &= row['allowed']==(row['loss'] if wanted else 0) and row['false']==0
            total.update(row)
        print(mode,dict(total))
    print('advance',ok)
    return ok


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    check()
