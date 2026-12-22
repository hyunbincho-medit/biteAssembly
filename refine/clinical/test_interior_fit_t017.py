"""E090. Matched E085 evaluation with a fresh reverse-order diagnostic."""
import time
import numpy as np
from .test_quartile_relief_t017 import ROOT,OUT as SOURCE,flat,panel,read,write,seal,guard
from .interior_fit_t017 import solve,propose
from .rim_cone_t017 import inspect
from .test_face_audit_t017 import dense

OUT = ROOT/'E090/fit1'
REF = 'ffcdc62700f02a8d80d7ac03dc5506ea24add8ee88d18717854f47f77aeffbe9'


def unit():
    guard()
    x = np.array([[i,j,0.] for i in range(-5,6) for j in range(-3,4)])
    n = np.tile([0.,0.,1.],(len(x),1))
    row = np.array([0.,0.,1.,0.,0.,0.])
    args = (x,n,x[:,0]*.01-.15,np.zeros(3),np.eye(6),row)
    step = solve(*args,.1)
    assert np.allclose(step,[0,0,.2/1.03,0,.1/10.03,0])
    assert np.isclose(row@solve(*args,.3),.3)
    args[2][0] = -20.
    assert np.linalg.norm(solve(*args,.1)-step)<.002


def trial(job,apex,seed,j):
    guard()
    m = flat.sampled(job,seed)
    q,up,low = job[1:4]
    t = time.monotonic()
    poses,action = propose(m,up,low,q,guard)
    elapsed = time.monotonic()-t
    alt,u,l = flat.reframe((m,*job[1:]),83001+j)
    other,again = propose(alt[0],alt[2],alt[3],alt[1],guard)
    error = None
    if poses and other:
        error = flat.displacement(m.up,poses['selected'],np.linalg.inv(l)@other['selected']@u)
    # No downstream metric is visible until both poses are frozen.
    out = dict(action=action,again=again,error=error,seconds=elapsed)
    if poses:
        p = poses['selected']
        out.update(metrics=flat.evaluate(job,poses,apex,[83002,j])['selected'],
                   full=flat.displacement(m.up,p,np.eye(4)),drift=flat.displacement(m.up,p,q),
                   cone=inspect(up,low,p,guard),flipped=inspect(up,(low[0],low[1][::-1]),p,guard),
                   independent=dense(job,p,j))
    return out


def run():
    unit()
    assert read(SOURCE/'done.json')==seal(SOURCE)==dict(n=158,sha256=REF)
    OUT.mkdir(parents=True)
    for tag,name,job,apex,seed,j in panel():
        guard()
        if tag.startswith('new_'):
            (OUT/tag).mkdir(exist_ok=True)
            write(OUT/tag/name,trial(job,apex,seed,j))
    meta = seal(OUT)
    assert meta['n']==96
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__' and __debug__:
    run()
