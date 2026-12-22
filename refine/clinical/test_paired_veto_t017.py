"""E050 replay. Previous E049 changes are fixed outside E044 keeps."""
import numpy as np
from .test_paired_vote_t017 import OUT as SOURCE,MODES,candidates,crop,guard,seal,write,displacement
from .check_partial_t017 import read
from .paired_veto_t017 import challenge

OUT = SOURCE.parent.parent/'E050'/'veto1'
REFERENCE = dict(n=93,sha256='7658b786f0f1e9de24bf9e6ca3a36e109adca37b56a5a4e4e0ef18e9cf11ba2e')


def trial(args,row):
    if row['action']!='keep':
        return dict(final=row['final'],veto=False)
    m,_,upper,lower,i,prior,pose,stop = args
    q,info = challenge(upper,lower,i,prior,pose,stop)
    assert row['paired']=='keep' and row['n']==info['n']
    return dict(**info,final=displacement(m.up,q,np.eye(4)),geometry=m.evaluate(q)[0])


def run():
    guard()
    assert seal(SOURCE)==REFERENCE==read(SOURCE/'done.json')
    OUT.mkdir(parents=True)
    for j,(name,ref,args) in enumerate(candidates(),1):
        for mode in MODES:
            guard()
            row = read(SOURCE/mode/(name+'.json'))
            assert (row['old'],row['new'])==(ref['old'],ref['new'])
            d = OUT/mode
            d.mkdir(exist_ok=True)
            info = trial(crop(args,mode),row)
            write(d/(name+'.json'),info)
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
