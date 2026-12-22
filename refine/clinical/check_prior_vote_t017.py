"""E040 independent decision recount and frame checks on synthetic surfaces."""
import json
from hashlib import sha256
import numpy as np
from scipy.spatial.transform import Rotation
from .check_area_vote_t017 import invariants, guard, Surface, probe, patch_sample
from .test_prior_vote_t017 import OUT as PANEL1
from .test_prior_noise_t017 import OUT as PANEL2
from .prior_vote_t017 import challenge, StableFace


def count(root, total):
    guard()
    h = sha256()
    files = sorted(root.glob('*/*.json'))
    for path in files:
        h.update(path.read_bytes())
    assert len(files)==total
    assert json.loads((root/'done.json').read_text())==dict(n=total,sha256=h.hexdigest())
    for d in sorted({f.parent for f in files}):
        guard()
        rows = [json.loads((d/f'{i:02}.json').read_text()) for i in range(36)]
        changed = [r for r in rows if r['action']=='ranked']
        for r in changed:
            assert r['safe']==(r['valid']>=50 and r['deep']==0 and r['contact']>=18)
            assert len(r['rivals'])<=3
            if r['rivals']:
                assert r['safe'] and r['polished'] is not None
                assert r['keep']==all(x<.98*r['polished'] for x in r['rivals'])
            else:
                assert not r['keep']
            assert r['keep']==(r['reason']=='keep')
        old = np.array([r['old'] for r in changed])
        new = np.array([r['new'] for r in changed])
        kept = np.array([r['keep'] for r in changed],bool)
        final = np.where(kept,new,old)
        def counts(a):
            return tuple(int(x.sum()) for x in ((old>5)&(a<=5),(old<=5)&(a>5),a-old>=.5))
        print(d.name,len(new),int(kept.sum()),counts(new),counts(final),
              'lost improvements',int(((new<old)&~kept).sum()))
    print(h.hexdigest())


def verify_geometry():
    guard()
    invariants(stable=True)
    # Deliberate cross-group ties, with the larger face first in the mesh.
    v = np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],[.1,0.,0.],[0.,.1,0.]])
    f = np.array([[0,1,2],[0,3,4]])
    x = np.array([[.02,.02,.4],[0,0,-.15],[2.,2.,2.]])
    d,j = StableFace(Surface(v,f)).closest(x)
    assert list(j[:2])==[0,0]
    np.testing.assert_allclose(d[:2],[.4,.15])
    m,_,_ = probe.flat(3.5)
    x,u = patch_sample(m)
    prior = np.eye(4)
    prior[:3,3] = [3.,1.,1.]
    p = np.eye(4)
    p[:3,3] = [.13,-.07,.03]
    base = challenge(x,u,m.lower,p,prior,guard)
    assert base['rivals'] and base['keep']
    for r in Rotation.random(3,random_state=40).as_matrix():
        t = np.array([-1.,2.,9.])
        v = m.lower.tri@r.T+t
        points,ids = np.unique(v.reshape(-1,3),axis=0,return_inverse=True)
        surface = Surface(points,ids.reshape(-1,3))
        a,b = p.copy(),prior.copy()
        for q in (a,b):
            q[:3,3] = r@q[:3,3]
        check = challenge(x@r.T+t,u@r.T,surface,a,b,guard)
        for k in ('keep','reason','safe','deep','contact','valid'):
            assert base[k]==check[k]
        for k in ('score','polished','rivals'):
            np.testing.assert_allclose(base[k],check[k],rtol=0,atol=1e-9)


if __name__=='__main__':
    verify_geometry()
    count(PANEL1,216)
    count(PANEL2,288)
