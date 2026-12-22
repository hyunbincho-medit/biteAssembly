"""E085. Use identical E083/E084 probes only where the frozen first step failed."""
from unittest.mock import patch
from . import test_closure_relief_t017 as flat, test_closure_tilt_t017 as tilt
from .quartile_relief_t017 import first,propose
from .test_closure_relief_t017 import guard, seal, write, read, ROOT

OUT = ROOT/'E085/quartile1'
SHAPES = ((3.08,.135),(3.59,.095))
SITES = ((-6.6,1.),(-4.2,-1.8),(-.6,3.),(2.2,-2.6),(4.2,1.8),(6.2,2.6),(9.8,-1.4),(11.4,.6))


def panel():
    for j,(tag,seed,k,i,h,job,apex) in enumerate(flat.inputs(),1):
        filename = f'{k}-{i}-{h}.json'
        if read(flat.OUT/tag/filename)['action']=='reverse':
            yield tag,filename,job,apex,seed,j
    for j,(tag,k,i,h,job,apex,seed) in enumerate(tilt.panel(),1):
        filename = f'{k}-{i}-{h}.json'
        if read(tilt.OUT/tag/filename)['action']=='reverse':
            yield tag,filename,job,apex,seed,1000+j
    with patch.object(tilt,'SHAPES',SHAPES),patch.object(tilt,'SITES',SITES), \
         patch.object(tilt,'HEIGHTS',(.5,.57)):
        for j,(tag,k,i,h,job,apex,seed) in enumerate(tilt.panel(),1):
            yield 'new_'+tag,f'{k}-{i}-{h}.json',job,apex,seed+100,2000+j


def run():
    guard()
    for path,n,h in [(flat.OUT,176,'30107136e521a4ba391a53f173e51ccee83f4bd8c0cffabe7aef7ffa124f2bf8'),
                      (tilt.OUT,96,'ffa620fdfb7de7f3e092fd417ad605b694fd13e23e3d4b7b84d19170f5302bac')]:
        assert read(path/'done.json')==seal(path)==dict(n=n,sha256=h)
    OUT.mkdir(parents=True)
    for tag,name,job,apex,seed,j in panel():
        guard()
        d = OUT/tag
        d.mkdir(exist_ok=True)
        trace = []
        original = first.screen
        def record(*args):
            z = original(*args)
            trace.append(z)
            return z
        with patch.object(flat,'propose',propose),patch.object(first,'screen',record):
            row = flat.trial(job,apex,seed,j,True)
        row['screen'] = trace
        write(d/name,row)
    meta = seal(OUT)
    assert meta['n']==158
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__' and __debug__:
    run()
