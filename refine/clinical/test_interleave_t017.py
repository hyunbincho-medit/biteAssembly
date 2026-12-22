"""E035 boundary, equivariance and synthetic routing tests."""
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from . import interleave_t017 as trial
from .test_live_equivalence_t017 import Geometry


def test_directions():
    rng = np.random.default_rng(35)
    p = rng.normal(size=(200,3))*[12,5,.2]
    n = np.tile([0.,0.,1.],(len(p),1))
    s = np.array(trial.directions(p,n))
    assert s.shape==(6,3)
    np.testing.assert_allclose(np.linalg.norm(s,axis=1),3,atol=1e-12)
    np.testing.assert_allclose(s.sum(0),0,atol=1e-12)
    cosine = (s@np.array(trial.offsets(p,n)).T/9).max(axis=1)
    np.testing.assert_allclose(cosine,np.sqrt(3)/2,atol=1e-12)
    for r in Rotation.random(8,random_state=rng).as_matrix():
        t = trial.directions(p@r.T+np.array([10.,-3.,.2]),n@r.T)
        err = np.linalg.norm((s@r.T)[:,None,:]-t,axis=2)
        assert np.max(err.min(1))<1e-10
    assert not trial.directions(p,n*0)
    assert not trial.directions(np.zeros_like(p),n)


def test_choices():
    first = dict(depth_mm=1.5,suspected_mm2=10,valid=140,contact_mm2=25.)
    old = dict(depth_mm=.8,suspected_mm2=5,valid=100,contact_mm2=49.9)
    new = dict(depth_mm=0.,suspected_mm2=0.,valid=100,contact_mm2=100.)
    assert trial.eligible(first,old)
    for k,v in [('depth_mm',1.49),('suspected_mm2',9.99),('valid',np.nan)]:
        assert not trial.eligible(dict(first,**{k:v}),old)
    for k,v in [('valid',99),('contact_mm2',50),('contact_mm2',np.inf)]:
        assert not trial.eligible(first,dict(old,**{k:v}))
    assert trial.qualifies(old,new,18,8.)
    for k,v in [('valid',99),('contact_mm2',99.99),('depth_mm',.5),('suspected_mm2',.1)]:
        assert not trial.qualifies(old,dict(new,**{k:v}),18,8.)
    assert not trial.qualifies(old,new,17,8.)
    assert not trial.qualifies(old,new,18,8.001)
    p = np.random.default_rng(35).normal(size=(250,3))*[7,3,.01]
    a,b = np.eye(4),np.eye(4)
    a[2,3] = -1.6
    m = Geometry(p,b,b)
    ln = np.tile([0.,0.,1.],(len(p),1))
    args = (m,p,ln,a,b,lambda:None)
    assert trial.propose(*args)[1]['action']=='unchanged'
    def evaluate(x):
        stats = first if np.array_equal(x,a) else old if np.array_equal(x,b) else new
        return stats,np.ones(150,bool),None
    m.evaluate = evaluate
    # Exercise the real solver and the exact-tie and invalid-pose fallbacks separately.
    pose,info = trial.propose(*args)
    assert trial.rigid(pose) and info['action'] in ('interleave','tie','rejected')
    candidate = b.copy()
    candidate[0,3] = 2.
    with patch.object(trial,'predict',return_value=(candidate,{})):
        assert trial.propose(*args)[1]['action']=='tie'
    with patch.object(trial,'predict',side_effect=[(candidate,{})]+[(b,{'reason':'bad'})]*5):
        pose,info = trial.propose(*args)
        assert info==dict(action='interleave',accepted=1) and np.array_equal(pose,candidate)
    with patch.object(trial,'predict',return_value=(np.zeros_like(b),{})):
        pose,info = trial.propose(*args)
        assert info['action']=='rejected' and np.array_equal(pose,b)


if __name__=='__main__':
    test_directions()
    test_choices()
