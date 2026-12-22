"""E057: fixed controls, then unseen sinusoidal crops at eight angles."""
from unittest.mock import patch
from copy import copy
import numpy as np
from . import test_rim_t017 as control
from .test_patch_rim_t017 import OUT as SOURCE, guard, read, seal
from .test_distort_t017 import fixture
from .test_open_edge_t017 import Surface, CenterSurface, write
from .dual_rim_t017 import classify

ROOT = SOURCE.parent.parent/'E057'
OUT = ROOT/'dual1'
FRESH = ROOT/'wave1'


def trial(data,theta,amp):
    guard()
    mesh,_,_,_,(v,f) = data
    axis = np.array([np.cos(theta),np.sin(theta)])
    xy = v[f].mean(1)[:,:2]
    y = xy@np.array([-axis[1],axis[0]])
    g = f[xy@axis+amp*np.sin(.55*y)>=-8]
    low = v,g
    m = copy(mesh)
    m.lower = CenterSurface(Surface(*low))
    old = np.eye(4)
    old[:3,3] = [*(4.5*axis),1.]
    alt = np.eye(4)
    before = m.evaluate(old)[2]
    valid = m.evaluate(alt)[2]
    lost = before&~valid
    detected = classify(m,low,alt,lost,guard)
    # Translate visible points vertically, without lateral alignment changes.
    lift = np.eye(4)
    lift[2,3] = 3.5
    off = valid&~m.evaluate(lift)[2]
    false = classify(m,low,lift,off,guard)
    assert not (detected&~lost).any() and not (false&~off).any()
    return dict(loss=int(lost.sum()),allowed=int(detected.sum()),lift=int(off.sum()),
                false=int(false.sum()),valid=int(valid.sum()))


def run():
    guard()
    assert seal(SOURCE)==read(SOURCE/'done.json')==dict(n=18,sha256='14ab1cb24fa9811ac03208974f65e8ae38fef4cbecaee0e088139cbf8e558d23')
    with patch.object(control,'classify',classify),patch.object(control,'OUT',OUT):
        control.run()
    guard()
    FRESH.mkdir()
    for period in (3.25,3.75,4.25):
        data = fixture(period,0,.09)
        for amp in (.35,1.25):
            d = FRESH/f'{period}-{amp}'
            d.mkdir()
            for i in range(8):
                row = trial(data,(i+.18)*np.pi/4,amp)
                write(d/f'{i}.json',row)
    meta = seal(FRESH)
    assert meta['n']==48
    write(FRESH/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
