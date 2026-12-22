"""Independent planar probes for E056 plus E053/E055 accounting."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from . import check_rim_t017 as checks
from .test_patch_rim_t017 import guard, OUT, classify
from .surface import Surface


def verify():
    guard()
    x,y = np.meshgrid(np.arange(0.,10.1,.5),np.arange(-6.,6.1,.5))
    v = np.column_stack([x.ravel(),y.ravel(),np.zeros(x.size)])
    w = x.shape[1]
    i = np.arange(len(v)).reshape(x.shape)[:-1,:-1].ravel()
    f = np.vstack([np.column_stack([i,i+1,i+w+1]),np.column_stack([i,i+w+1,i+w])])
    q = np.array([[-3.,0.,.1],[-6.1,0.,0.],[.5,0.,3.],[1.,1.,.1],
                  [-3.,0.,.1],[-3.,0.,3.],[12.5,0.,.3]])
    normals = np.tile([0.,0.,-1.],(len(q),1))
    normals[4]*=-1
    rng = np.random.default_rng(5601)
    for r in Rotation.random(10,random_state=rng).as_matrix():
        guard()
        low = (v@r.T+7,rng.permutation(f))
        m = SimpleNamespace(up=q@r.T+7,un=normals@r.T,lower=Surface(*low))
        result = classify(m,low,np.eye(4),np.ones(len(q),bool),guard)
        assert result.tolist()==[True,False,False,False,False,False,True]
    with patch.object(checks,'OUT',OUT):
        return checks.check()


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    verify()
