"""Recount E039 decisions independently and test geometry invariants."""
from hashlib import sha256
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .test_area_vote_t017 import OUT, guard, probe, patch_sample
from .area_vote_t017 import challenge, sample
from .surface import Surface


def invariants(stable=False):
    guard()
    tri = np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],
                    [[2.,0.,0.],[5.,0.,0.],[2.,1.,0.]]])
    x,n = sample(tri, np.ones(2,bool), count=50000)
    sel = x[:,0]>=2
    assert abs(sel.mean()-.75)<.01
    for a,t in zip((x[~sel],x[sel]),tri):
        np.testing.assert_allclose(a.mean(0),t.mean(0),atol=.01)
    assert (n==[0,0,1]).all()
    m,_,_ = probe.flat(4.)
    p,u = patch_sample(m)
    pose = np.eye(4)
    # Move away from exact facet boundaries.
    pose[:3,3] = [.035,-.026,.018]
    if stable:
        from .stable_face_t017 import StableFace
        m.lower = StableFace(m.lower)
    base = challenge(p,u,m.lower,pose,guard)
    assert base['keep']
    for r in Rotation.random(3, random_state=39).as_matrix():
        guard()
        t = np.array([-5.,8.,3.])
        v = m.lower.tri @ r.T + t
        # Preserve adjacency by sharing vertices.
        points, ids = np.unique(v.reshape(-1,3),axis=0,return_inverse=True)
        lower = probe.CenterSurface(Surface(points,ids.reshape(-1,3)))
        if stable:
            lower = StableFace(lower)
        other = pose.copy()
        other[:3,3] = r@pose[:3,3]
        s = challenge(p@r.T+t,u@r.T,lower,other,guard)
        for k in ('contact','deep','valid','safe','keep'):
            assert base[k]==s[k]
        np.testing.assert_allclose(sorted(base['rivals']),sorted(s['rivals']),atol=1e-9)
        np.testing.assert_allclose(base['score'],s['score'],atol=1e-9)
    assert not challenge(p,-u,m.lower,pose,guard)['keep']
    assert not challenge(p[:49],u[:49],m.lower,pose,guard)['keep']
    deep = np.eye(4)
    deep[2,3] = -.8
    assert not challenge(p,u,m.lower,deep,guard)['keep']


def recount():
    guard()
    files = sorted(OUT.glob('*/*.json'))
    done = json.loads((OUT/'done.json').read_text())
    assert 216==len(files)==done['n']
    h = sha256()
    for path in files:
        h.update(path.read_bytes())
    assert done['sha256']==h.hexdigest()
    for d in sorted({f.parent for f in files}):
        guard()
        data = [json.loads((d/f'{i:02}.json').read_text()) for i in range(36)]
        rows = [r for r in data if r['action']=='ranked']
        for r in rows:
            assert r['safe']==(r['deep']==0 and r['contact']>=18 and r['valid']>=50)
            assert len(r['rivals'])==24 and all(0<=x<=1 for x in r['rivals']+[r['score']])
            assert r['keep']==(r['safe'] and all(r['score']>x*1.1 for x in r['rivals']))
        old,new = np.array([(r['old'],r['new']) for r in rows]).T
        for key in ('safe','keep'):
            accept = np.array([r[key] for r in rows])
            final = np.where(accept,new,old)
            print(d.name,key,'kept/rescued/lost/new5/ge05',int(accept.sum()),
                  int(((old>5)&(final<=5)).sum()),int(((old>5)&(new<=5)&(final>5)).sum()),
                  int(((old<=5)&(final>5)).sum()),int((final-old>=.5).sum()))
    print(h.hexdigest())


if __name__=='__main__':
    recount()
    invariants(stable=True)
