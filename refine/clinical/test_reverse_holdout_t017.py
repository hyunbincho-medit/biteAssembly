"""E071. Transfer to previously frozen single and multi-vote negative crops."""
import numpy as np
from .test_reverse_depth_t017 import (OUT as PREV,read,seal,guard,write,compare,predict,
                                      accepted,missed)
from .check_reverse_depth_t017 import check,consistent
from .test_reuse_region_t017 import OUT as SOURCE,candidates,crop
from .test_spike_t017 import perturb,trial

OUT = PREV.parent.parent/'E071'/'reverse2'
SITES = [(-3.4,2.2),(1.8,-2.2),(9.4,.6)]
HEIGHTS = (.26,1.05)


def assess(args,apex,j):
    r,q = trial(args,apex,predict)
    if not accepted(r):
        return r
    t = compare(args,q,7101+j)
    r['reverse'] = t
    return r


def run():
    guard()
    assert check()
    assert seal(SOURCE)['sha256']=='51941f151501f6b6ea29bed3a6dc1d9ce386daa58dea718d3424b976a0316114'
    OUT.mkdir(parents=True)
    j = 0
    for name,_,args in candidates():
        path = SOURCE/'negative'/(name+'.json')
        if not path.exists() or read(path)['reuse']['info']['action']=='keep':
            continue
        local = crop(args,'negative')
        d = OUT/name
        d.mkdir()
        for i,site in enumerate(SITES):
            for height in HEIGHTS:
                guard()
                job,apex = perturb(local,site,height)
                write(d/f'{i}-{height}.json',assess(job,apex,j))
                j += 1
        print('saved',j)
    meta = seal(OUT)
    assert meta['n']==j==24
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
