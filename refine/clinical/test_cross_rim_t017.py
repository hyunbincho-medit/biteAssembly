"""E062. Single-phase fallback and decision replay."""
import numpy as np
from .test_rim_rescue_t017 import cases,guard,read,write,seal,displacement
from .test_selective_rim_t017 import OUT as SOURCE
from .check_selective_rim_t017 import check
from .cross_rim_t017 import predict

OUT = SOURCE.parent.parent/'E062'/'cross1'


def evaluate(args,b):
    guard()
    m = args[0]
    q,info = predict(*args,b['trials'])
    if info['reason']!='accepted':
        assert np.array_equal(q,args[5])
    assert m.evaluate(args[5])[0]==b['geometry']
    return dict(old=b['final'],after=displacement(m.up,q,np.eye(4)),before=b['geometry'],
                result=m.evaluate(q)[0],info=info)


def run():
    guard()
    check()
    OUT.mkdir(parents=True)
    for group,key,b,args in cases():
        guard()
        mode,name = key.split('-',1)
        ref = read(SOURCE/mode/(name+'.json'))
        if ref['action']=='rollback':
            assert b['final']==ref['after']
            (OUT/mode).mkdir(exist_ok=True)
            write(OUT/mode/(name+'.json'),evaluate(args,b))
    meta = seal(OUT)
    assert meta['n']==1
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
