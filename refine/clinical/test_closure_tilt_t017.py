"""E084. Rotation, lateral offsets and cut-edge variability on fresh surfaces."""
import numpy as np
from scipy.spatial.transform import Rotation
from .test_closure_relief_t017 import (ROOT, OUT as SOURCE, read, seal, write, guard, trial)
from .test_contact_relief_t017 import fixture, observed, perturb

OUT = ROOT/'E084/tilt1'
SHAPES = ((3.38,.1),(3.77,.15))
SITES = ((-6.2,-1.4),(-3.8,3.),(-1.,-3.),(1.4,2.2),(4.6,.2),(6.6,-2.2),(8.6,3.),(11.,-1.8))
HEIGHTS = (.51,.58)


def panel():
    for k,(period,amp) in enumerate(SHAPES):
        m,_,_,upper,lower = fixture(period,k,amp)
        eye = np.eye(4)
        job = observed((m,eye,upper,lower,k,eye,eye,guard),'wavy')
        for i,site in enumerate(SITES):
            for j,h in enumerate(HEIGHTS):
                guard()
                args,apex = perturb(job,site,h)
                idx = 16*k+2*i+j
                for tag,z in [('neutral',0.),('tilt',-.23),('lateral',-.26)]:
                    q = np.eye(4)
                    sign = (-1)**(i+k)
                    angle = .45 if tag!='lateral' else .85
                    q[:3,:3] = Rotation.from_euler('xy',[angle*sign,angle*(2*j-1)],degrees=True).as_matrix()
                    size = .18 if tag=='lateral' else .045
                    q[:3,3] = [sign*size,(1-2*j)*size/2,z]
                    yield tag,k,i,h,(args[0],q,*args[2:]),apex,8500+idx


def run(expected):
    guard()
    assert read(SOURCE/'done.json')==seal(SOURCE)==dict(n=176,sha256=expected)
    OUT.mkdir(parents=True)
    for j,(tag,k,i,h,job,apex,seed) in enumerate(panel(),1):
        guard()
        d = OUT/tag
        d.mkdir(exist_ok=True)
        write(d/f'{k}-{i}-{h}.json',trial(job,apex,seed,1000+j,True))
    meta = seal(OUT)
    assert meta['n']==96
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__' and __debug__:
    run('30107136e521a4ba391a53f173e51ccee83f4bd8c0cffabe7aef7ffa124f2bf8')
