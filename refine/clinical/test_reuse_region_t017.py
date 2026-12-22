"""Compare the single-pass implementation against fresh E066 inference."""
from hashlib import sha256
import time
import numpy as np
from .test_region_keep_t017 import (OUT as PREV,PANEL,guard,generate,observed,read,
                                    write,seal,predict as baseline)
from .test_paired_veto_t017 import SOURCE,candidates,crop
from .reuse_region_t017 import predict

OUT = PREV.parent.parent/'E068'/'reuse1'


def cases():
    for name,_,args in generate():
        if args is not None and read(PANEL/name/'flat.json')['base']['action']=='keep':
            yield 'panel',name,observed(args,'flat')
    for name,_,args in candidates():
        if read(SOURCE/'negative'/(name+'.json'))['action']=='keep':
            yield 'negative',name,crop(args,'negative')


def timed(fn,args):
    guard()
    start = time.perf_counter()
    q,info = fn(*args)
    seconds = time.perf_counter()-start
    assert np.isfinite(q).all() and q.shape==(4,4)
    return dict(seconds=seconds,info=info,pose=sha256(q.tobytes()).hexdigest())


def run():
    guard()
    for d,h in ((PREV,'a5f87bdf7cd1a7692d91f8eb6109dc15595f0848dbe614f0168892284b93e22d'),
                (PANEL,'a3de14a7848018fbd4397a0edaa893019529c4af20d05c9f284949516af12aa2'),
                (SOURCE,'7658b786f0f1e9de24bf9e6ca3a36e109adca37b56a5a4e4e0ef18e9cf11ba2e')):
        assert seal(d)==read(d/'done.json') and seal(d)['sha256']==h
    OUT.mkdir(parents=True)
    for j,(group,key,args) in enumerate(cases()):
        guard()
        folder = OUT/group
        folder.mkdir(exist_ok=True)
        pair = [('base',baseline),('reuse',predict)]
        row = {k:timed(fn,args) for k,fn in pair[::1-2*(j%2)]}
        write(folder/(key+'.json'),dict(order=j,**row))
        assert all(row['base'][k]==row['reuse'][k] for k in ('info','pose'))
        if j%5==4:
            print('pairs',j+1)
    meta = seal(OUT)
    assert meta['n']==j+1
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
