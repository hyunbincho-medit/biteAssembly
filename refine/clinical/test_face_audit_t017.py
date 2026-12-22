"""E086. Freeze E085 decisions before measuring out-of-sample forward depth."""
from copy import copy
import numpy as np
from .test_quartile_relief_t017 import (OUT as SOURCE, ROOT, panel, flat, guard,
                                        seal, write, read, propose)
from .test_relieve_t017 import topology,sample
from .face_audit_t017 import inspect,veto

OUT = ROOT/'E086/faces1'


def planes():
    x,y = np.meshgrid(np.arange(9.),np.arange(9.))
    v = np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
    j = np.arange(len(v)).reshape(9,9)[:-1,:-1].ravel()
    f = np.vstack([np.column_stack([j,j+1,j+10]),np.column_stack([j,j+10,j+9])])
    for z in (-.6,-.4,.6,3.):
        r = inspect((v+[0.,0.,z],f[:,::-1]),(v,f),np.eye(4),guard)
        assert veto(r)==(z in (-.6,3.))
        if z==-.6:
            assert all(v==d>0 and not o for v,d,o in r['nodes'])


def dense(job,p,seed):
    guard()
    m = copy(job[0])
    v,f = job[2]
    tri,_,good,_ = topology(v,f[:len(f)//2])
    m.up,m.un = sample(tri,good,[8602,seed],16384)
    m.mask = np.ones(len(m.up),bool)
    stats,_,_ = m.evaluate(p)
    return stats['depth_mm']


def run():
    guard()
    assert read(SOURCE/'done.json')==seal(SOURCE)==dict(n=158,sha256='ffcdc62700f02a8d80d7ac03dc5506ea24add8ee88d18717854f47f77aeffbe9')
    OUT.mkdir(parents=True)
    for tag,name,job,_,seed,j in panel():
        guard()
        if not tag.startswith('new_'):
            continue
        src = read(SOURCE/tag/name)
        if 'selected' not in src['metrics']:
            continue
        m = flat.sampled(job,seed)
        q,up,low = job[1:4]
        result,action = propose(m,up,low,q,guard)
        assert action==src['action']
        p = result['selected']
        report = inspect(up,low,p,guard)
        alt,u,l = flat.reframe((m,*job[1:]),8601+j)
        changed = inspect(alt[2],alt[3],l@p@np.linalg.inv(u),guard)
        assert flat.displacement(m.up,p,np.eye(4))==src['full']['selected']
        row = dict(report=report,changed=changed,independent=dense(job,p,j),base=dense(job,q,j))
        d = OUT/tag
        d.mkdir(exist_ok=True)
        write(d/name,row)
    meta = seal(OUT)
    assert meta['n']==24
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__' and __debug__:
    planes()
    run()
