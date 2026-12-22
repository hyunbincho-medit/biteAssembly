"""E064 single winner plus multi-phase controls. No evaluation inputs to evaluate()."""
import numpy as np
from .test_dense_rim_t017 import OUT as PREV,guard,seal,write,displacement,read,inputs
from .check_dense_rim_t017 import check
from .spatial_rim_t017 import evaluate

OUT = PREV.parent.parent/'E064'/'regions1'


def trial(args,b):
    guard()
    q,info = evaluate(*args,b['trials'])
    m = args[0]
    if info['reason']!='accepted':
        assert np.array_equal(q,args[5])
    return dict(info=info,after=displacement(m.up,q,np.eye(4)),stats=m.evaluate(q)[0])


def run():
    guard()
    assert seal(PREV)['sha256']=='1c919e5682604f4a97c925559d3f56769c5e68c180eb4ab1a2410eb8c6da732a'
    assert check()
    OUT.mkdir(parents=True)
    for mode,key,args,a,b,r in inputs():
        guard()
        if not b['veto']:
            continue
        d = OUT/mode
        d.mkdir(exist_ok=True)
        write(d/(key+'.json'),trial(args,b))
    meta = seal(OUT)
    assert meta['n']==10
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
