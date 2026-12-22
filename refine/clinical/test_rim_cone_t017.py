"""E088. Synthetic warning audit, original sample alarms remain binding."""
import time
import numpy as np
from .test_forward_feature_t017 import OUT as PREV,ROOT,guard,write,seal,read,replay,flat
from .rim_cone_t017 import inspect,clip,closest,boundary

OUT = ROOT/'E088/cone1'
REF = '719221a1dd666cd83cec9e512c37ed9f57d3b628ae4e80e99eb99e981e658c7c'


def unit():
    guard()
    tri = np.array([[-1.,-1.,1.],[1.,-1.,1.],[0.,2.,1.]])
    n = np.array([0.,0.,1.])
    assert np.allclose(closest(tri,n),n)
    assert np.allclose(closest(clip(tri,np.array([1,0,0]),-.5),n),[-.5,0,1])
    assert not len(clip(tri,n,0))
    assert np.allclose(closest(clip(tri,np.array([1,0,0]),-1),n),tri[0])
    assert boundary(np.array([[0,1,2],[0,2,3]]))[0]=={1,2,3}
    x,y = np.meshgrid(np.arange(8.),np.arange(8.))
    v = np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
    j = np.arange(len(v)).reshape(8,8)[:-1,:-1].ravel()
    f = np.vstack([np.column_stack([j,j+1,j+9]),np.column_stack([j,j+9,j+8])])
    for z,expected in [(-.6,True),(-.4,False),(3.,False)]:
        r = inspect((v+[0.,0.,z],f[:,::-1]),(v,f),np.eye(4),guard)
        assert bool(r['hits'])==bool(r['cells'])==expected


def run():
    unit()
    assert read(PREV/'done.json')==seal(PREV)==dict(n=24,sha256=REF)
    OUT.mkdir(parents=True)
    for tag,name,job,p,_,j,_,_ in replay():
        guard()
        alt,u,l = flat.reframe(job,8801+j)
        t = time.monotonic()
        original = inspect(*job[2:4],p,guard)
        elapsed = time.monotonic()-t
        changed = inspect(*alt[2:4],l@p@np.linalg.inv(u),guard)
        (OUT/tag).mkdir(exist_ok=True)
        write(OUT/tag/name,dict(original=original,changed=changed,seconds=elapsed))
    meta = seal(OUT)
    assert meta['n']==24
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__' and __debug__:
    run()
