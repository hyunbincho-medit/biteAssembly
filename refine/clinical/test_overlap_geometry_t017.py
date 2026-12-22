"""Visibility check with independent coordinate frames, ties and sparse subsets."""
from scipy.spatial.transform import Rotation
import numpy as np
from bitedata.refine import apply
from .test_partial_t017 import guard,panel
from .overlap_t017 import compare,stronger,Surface,StableFace,topology,sample
from .area_vote_t017 import support
from .support import inspect_pose


def frame(rng):
    q = np.eye(4)
    q[:3,:3] = Rotation.random(random_state=rng).as_matrix()
    q[:3,3] = rng.normal(0,20,3)
    return q


def run():
    guard()
    rng = np.random.default_rng(4802)
    _,_,_,upper,(v,f) = panel.fixture(4.15,1,0.)
    f = f[v[f].mean(1)[:,0]<=7]
    surf = StableFace(Surface(v,f))
    tri,_,good,_ = topology(*upper)
    x,u = sample(tri,good,4801,8192)
    active = np.flatnonzero(x[:,2]<2)[:2048]
    x,u = x[active],u[active]
    a,b = np.eye(4),np.eye(4)
    b[0,3] = -8.
    rows = compare(x,u,surf,a,b,guard)
    assert stronger(rows,'target') and not stronger(rows,'winner')
    assert stronger(compare(x,u,surf,b,a,guard),'winner')
    same = compare(x,u,surf,a,a,guard)
    sparse = compare(x[:540],u[:540],surf,a,b,guard)
    assert not any(stronger(r,k) for r in (same,sparse) for k in ('target','winner'))
    for j,offset in enumerate((0,512)):
        keep = np.ones(len(x),bool)
        keep[:offset] = False
        for q in (a,b):
            keep &= inspect_pose(x,u,np.ones(len(x),bool),surf,q)[4]
        assert keep.sum()==rows[j]['n']
        for tag,p in [('target',a),('winner',b)]:
            s = support(x[keep],u[keep],surf,p)[0]
            for k in ('contact','deep','score'):
                np.testing.assert_allclose(s[k],rows[j][tag][k],atol=1.e-12,rtol=0.)
    for _ in range(4):
        guard()
        upper_frame,lower_frame = frame(rng),frame(rng)
        local = StableFace(Surface(apply(lower_frame,v),f))
        aa,bb = [lower_frame@p@np.linalg.inv(upper_frame) for p in (a,b)]
        other = compare(apply(upper_frame,x),u@upper_frame[:3,:3].T,local,aa,bb,guard)
        assert stronger(other,'target')
        for r,s in zip(rows,other):
            assert r['n']==s['n']
            for k in ('target','winner'):
                for key in r[k]:
                    np.testing.assert_allclose(r[k][key],s[k][key],atol=1.e-10,rtol=0.)
    print('paired score, ordering, tie, sparse, independent frames passed')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
