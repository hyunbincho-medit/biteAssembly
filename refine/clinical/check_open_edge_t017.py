"""Verify E053 accounting, a known directed square and rigid frame changes."""
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from types import SimpleNamespace
from .test_open_edge_t017 import OUT, SOURCE, MODES, seal, read, guard, perimeter, explain, Surface


def square():
    v = np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    f = np.array([[0,1,2],[0,2,3]])
    i,j,_ = perimeter(v,f)
    assert set(zip(i,j))=={(0,1),(1,2),(2,3),(3,0)}
    assert perimeter(v,f[:,::-1]) is not None
    assert perimeter(v,np.vstack([f,f[0]])) is None
    assert perimeter(v,np.array([[0,1,2],[0,3,2]])) is None
    assert perimeter(np.vstack([v,v+2]),np.vstack([f,f+4])) is None
    assert perimeter(v,np.array([[0,1,2],[0,3,1],[0,2,3],[1,3,2]])) is None
    x = np.array([[.4,-3.,.1],[.4,-7.,.1],[.4,-3.,.1],[.4,-3.,.1],[.4,.1,.1]])
    n = np.tile([0.,0.,-1.],(len(x),1))
    n[2] *= -1
    for r in Rotation.random(8,random_state=5301).as_matrix():
        guard()
        low = (v@r.T+4,f)
        m = SimpleNamespace(up=x@r.T+4,un=n@r.T,lower=Surface(*low))
        result,why = explain(m,low,np.eye(4),np.array([1,1,1,0,1],bool),guard)
        assert why=='simple' and result.tolist()==[True,False,False,False,True]


def verify():
    guard()
    square()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json') and meta['n']==18
    print(meta)
    ok = True
    for mode in MODES:
        guard()
        total = Counter()
        for path in (SOURCE/'veto1').glob('*.json'):
            a = read(path)
            b = read(OUT/path.stem/(mode+'.json'))
            assert 0<=b['contact']<=b['valid']<=320
            assert b['prior']-b['valid']==b['loss']-b['gain']
            assert 0<=b['explained']<=b['loss']<=b['prior']<=320
            if mode=='cut':
                assert [b[k] for k in ('prior','loss','gain','valid','contact')]==[
                      a[k] for k in ('prior','loss','gain','alt','alt_contact')]
            if mode=='whole':
                assert b['loss']==0 and b['valid']==a['full_alt']
            if mode in ('hole','flip','mixed'):
                assert b['reason']=='topology' and b['explained']==0 and b['loss']>0
            elif mode!='whole':
                ok &= b['loss']==b['explained']>0
            total.update({k:b[k] for k in ('loss','gain','explained','contact')})
            total['all']+=int(b['loss']==b['explained']>0)
        print(mode,dict(total))
    print('advance',ok)
    return ok


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    verify()
