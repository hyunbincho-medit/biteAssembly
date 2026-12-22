"""Checks for the E044 rigid update, two-phase row and paired outcomes."""
from collections import Counter
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .test_rigid_vote_t017 import OUT, fresh, guard, seal, REFERENCE, panels
from .test_phase_t017 import SOURCE, REFERENCE as ORIGINAL
from .rigid_vote_t017 import refine, StableFace
from .surface import Surface
from .motion_guard import rigid
from .check_replicate_t017 import accepted


def test_update():
    guard()
    mesh,v,_ = panels.probe.flat(3.8)
    _,ind = np.unique(mesh.lower.tri.reshape(-1,3),axis=0,return_inverse=True)
    vertices = np.unique(mesh.lower.tri.reshape(-1,3),axis=0)
    f = ind.reshape(-1,3)
    # Use off-vertex samples to avoid ambiguities in nearest-face normals.
    x,u = panels.patch_sample(mesh,4401)
    x,u = x[:256],u[:256]
    seed = np.eye(4)
    seed[:3,:3] = Rotation.from_rotvec([.04,-.03,.02]).as_matrix()
    seed[:3,3] = [.3,.2,.4]
    lower = StableFace(Surface(vertices,f))
    result = refine(x,u,lower,seed,guard)
    assert rigid(result)
    pivot = np.r_[x.mean(0),1.]
    assert np.linalg.norm((seed-result)@pivot)<=1.5+1.e-10
    assert Rotation.from_matrix(result[:3,:3]@seed[:3,:3].T).magnitude()<=np.deg2rad(3)+1.e-10
    for rotation in Rotation.random(6,random_state=4401).as_matrix():
        frame = np.eye(4)
        frame[:3,:3],frame[:3,3] = rotation,[4.,-5.,10.]
        moved = StableFace(Surface(vertices@rotation.T+frame[:3,3],f))
        z = refine(x,u,moved,frame@seed,guard)
        np.testing.assert_allclose(frame@result,z,rtol=0,atol=1.e-9)
    assert refine(x[:49],u[:49],lower,seed,guard) is None
    assert refine(x*0,u,lower,seed,guard) is None
    def stop():
        raise SystemExit(75)
    try:
        refine(x,u,lower,seed,stop)
        raise AssertionError()
    except SystemExit as exc:
        assert exc.code==75
    print('rigid update passed')


def check(v):
    if v['target'] is None or len(v['grids'])!=2:
        return False
    assert 0<=v['target']<=1.000001
    for trials in v['grids']:
        assert len(trials)<=3
        scores = [x['initial'] for x in trials if x]
        assert scores==sorted(scores,reverse=True)
        far = False
        for t in trials:
            if t is None:
                continue
            assert 0<=t['score']<=1.000001 and 0<=t['distance']<np.inf
            if t['distance']>=2:
                far = True
                if t['score']>=.98*v['target']:
                    return False
        if not far:
            return False
    return True


def verify():
    guard()
    assert seal(fresh.OUT)==dict(n=432,sha256=REFERENCE)
    assert seal(SOURCE)==dict(n=360,sha256=ORIGINAL)
    assert seal(OUT)==json.loads((OUT/'done.json').read_text())
    assert seal(OUT)['n']==34
    print(seal(OUT))
    for src,key,n in [(fresh.OUT,'base',12),(SOURCE,'keep',22)]:
        counts = Counter()
        values = []
        for p in src.glob('*/*.json'):
            guard()
            ref = json.loads(p.read_text())
            if not ref.get(key):
                continue
            row = json.loads((OUT/p.relative_to(src)).read_text())
            assert accepted(row['first'])
            assert all(v==ref.get('first',ref)[k] for k,v in row['first'].items())
            keep = check(row['extra'])
            assert keep==row['keep']==row['extra']['keep']
            old,new = row['old'],row['new']
            assert (old,new)==(ref['old'],ref['new'])
            counts[keep,old>5>=new,old<=5<new,new-old>=.5]+=1
            after = new if keep else old
            values.append([keep,old>5>=after,old<=5<after,after-old>=.5,
                           after>old,after>5,after-old])
        assert len(values)==n
        x = np.array(values)
        print(src.name,counts,x[:,:-1].sum(0).astype(int).tolist(),x[:,-1].mean())


if __name__=='__main__':
    test_update()
    verify()
