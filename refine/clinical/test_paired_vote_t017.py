"""E049. Both E045 and E049 use the observed lower surface for geometry."""
from copy import copy
import numpy as np
from .test_partial_t017 import candidates,guard,seal,write,displacement
from .test_overlap_t017 import OUT as SOURCE
from .test_conflict_t017 import OUT as PREV
from .surface import Surface
from .center_surface_t017 import CenterSurface
from .paired_vote_t017 import predict

OUT = SOURCE.parent.parent/'E049'/'crop1'
MODES = ('whole','negative','positive')


def crop(args,mode):
    mesh,initial,upper,(v,f),i,prior,pose,stop = args
    x = v[f].mean(1)[:,0]
    if mode=='negative':
        f = f[x>=-8]
    elif mode=='positive':
        f = f[x<=8]
    elif mode!='whole':
        raise ValueError(mode)
    local = copy(mesh)
    local.lower = CenterSurface(Surface(v,f))
    return local,initial,upper,(v,f),i,prior,pose,stop


def trial(args):
    base,result,info = predict(*args)
    m = args[0]
    old,new,after,paired = [displacement(m.up,q,np.eye(4)) for q in (*args[5:7],base,result)]
    stats = [m.evaluate(q)[0] for q in (base,result)]
    return dict(stage='ranked',old=old,new=new,after=after,final=paired,geometry=stats,**info)


def run():
    guard()
    assert seal(SOURCE)==dict(n=155,sha256='6f3106a4eb1565f062e665b8683b9e03d9bcbec8a5625865028ac855f499ad68')
    assert seal(PREV)==dict(n=23,sha256='102462b943b7a453a4b87ef91bebe1dde524919e5f7b5f512272ff23f13fefbc')
    OUT.mkdir(parents=True)
    for j,(name,ref,args) in enumerate(candidates(),1):
        for mode in MODES:
            guard()
            d = OUT/mode
            d.mkdir(exist_ok=True)
            row = trial(crop(args,mode))
            assert (row['old'],row['new'])==(ref['old'],ref['new'])
            write(d/(name+'.json'),row)
        if j%5==0:
            print('sets',j)
    meta = seal(OUT)
    assert meta['n']==93
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
