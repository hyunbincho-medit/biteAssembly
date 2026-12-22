"""E048 paired replay for E045 replacements. All other rows remain fixed."""
import numpy as np
from .test_partial_t017 import (ROOT,MODES,candidates,change,guard,seal,write,displacement,panel)
from .check_partial_t017 import read,pairs
from .overlap_t017 import predict
from .rescore_t017 import predict as rescore

OUT = ROOT.parent.parent/'E048'/'overlap1'
REFERENCE = dict(n=124,sha256='cd6377bc4424d08ca2629fbed1430129416f96354a34f1a593015a4fb9dbb1fe')


def review(args,row,seed,proposal=None):
    guard()
    if row['action']!='replace':
        return dict(action=row['action'],after=row['after'])
    if proposal is None:
        proposal,details = rescore(*args,seed=seed)
        assert details.pop('extra')==row['vote']['extra']
        assert all(row[k]==v for k,v in details.items())
    m,_,upper,lower,i,prior,pose,stop = args
    assert displacement(m.up,proposal,np.eye(4))==row['after']
    result,info = predict(upper,lower,i,prior,pose,proposal,stop,seed)
    return dict(**info,after=displacement(m.up,result,np.eye(4)))


def run():
    guard()
    assert seal(ROOT)==REFERENCE==read(ROOT/'done.json')
    table = {(mode,key):r for mode,key,_,r in pairs()}
    OUT.mkdir(parents=True)
    tested = 0
    for name,ref,args in candidates():
        for mode in ('full',*MODES):
            guard()
            row = ref if mode=='full' else table.pop((mode,name))
            variant = args
            if mode!='full' and row['action']=='replace':
                variant,stats = change(args,mode)
                assert stats==row['mesh']
            info = review(variant,row,4503)
            (OUT/mode).mkdir(exist_ok=True)
            write(OUT/mode/(name+'.json'),info)
            tested += row['action']=='replace'
    assert not table
    meta = seal(OUT)
    assert meta['n']==155
    write(OUT/'done.json',meta)
    print(meta,'reviewed',tested)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
