"""E070. Recreate E069 decisions and keep reverse-depth flags separate from RMSE."""
import time
import numpy as np
from .test_spike_t017 import OUT as PREV,cases,read,write,guard,seal,apex_depth,displacement
from .check_spike_t017 import accepted,missed
from .reuse_region_t017 import predict
from .reverse_depth_t017 import screen
from .test_region_keep_t017 import reframe

OUT = PREV.parent.parent/'E070'/'reverse1'


def compare(args,q,seed):
    guard()
    tick = time.perf_counter()
    info = screen(args[2],args[3],q,guard)
    elapsed = time.perf_counter()-tick
    other,u,l = reframe(args,seed)
    alt = screen(other[2],other[3],l@q@np.linalg.inv(u),guard)
    return dict(seconds=elapsed,screen=info,other=alt)


def run():
    guard()
    assert seal(PREV)==read(PREV/'done.json') and seal(PREV)['sha256']=='f2324b7d8c3a3956f124f627ae76cfc8b66af1ed48fb64f502a82cad81c84130'
    OUT.mkdir(parents=True)
    for j,(name,key,args,apex) in enumerate(cases(),1):
        guard()
        path = name+'/'+key+'.json'
        r = read(PREV/path)
        assert r['base']=='keep'
        q,info = predict(*args)
        assert info==r['info'] and displacement(args[0].up,q,np.eye(4))==r['selected']['rmse']
        assert apex_depth(args[2],q,apex)==r['selected']['apex']
        report = dict(accepted=accepted(r))
        if accepted(r):
            for k,p in enumerate((q,args[5],args[6])):
                report[('candidate','prior','old')[k]] = compare(args,p,7001+3*j+k)
        (OUT/name).mkdir(exist_ok=True)
        write(OUT/path,report)
        if j%8==0:
            print('saved',j)
    meta = seal(OUT)
    assert meta['n']==32
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
