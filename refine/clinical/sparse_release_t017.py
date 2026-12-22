"""E030. Keep the original solver output when the release lacks support."""
import numpy as np
from .motion_guard import rigid


def prefer_base(start, base, retained, final, first, solver):
    if not all(rigid(t) for t in (start, base, retained, final)):
        raise ValueError('nonrigid transform')
    if (np.array_equal(retained,start) or np.array_equal(retained,base)
            or not np.array_equal(final,retained)):
        return False
    return (0 <= first['contact_mm2'] <= 20 and 0 < solver['contact_mm2'] < 50
            and solver['suspected_mm2']==0 and solver['depth_mm']==0)


def test_selection():
    a,b,c,d = [np.eye(4) for _ in range(4)]
    b[0,3],c[0,3],d[0,3] = .2,.3,.4
    x = dict(contact_mm2=20)
    y = dict(contact_mm2=49.9, suspected_mm2=0, depth_mm=0)
    assert prefer_base(a,b,c,c,x,y)
    assert not prefer_base(a,b,c,d,x,y)
    assert not prefer_base(a,b,a,a,x,y)
    assert not prefer_base(a,b,b,b,x,y)
    assert not prefer_base(a,b,c,c,dict(contact_mm2=20.01),y)
    for change in (dict(contact_mm2=50),dict(suspected_mm2=.1),dict(depth_mm=.6)):
        assert not prefer_base(a,b,c,c,x,dict(y,**change))
    rot = np.eye(4)
    rot[:2,:2] = [[0,-1],[1,0]]
    assert prefer_base(*(rot@t@rot.T for t in (a,b,c,c)),x,y)
