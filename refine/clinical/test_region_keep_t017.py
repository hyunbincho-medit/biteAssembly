"""E066. Verify end-to-end replay and independent upper and lower frame changes."""
from copy import copy
import time
import numpy as np
from scipy.spatial.transform import Rotation
from bitedata.refine import apply
from .test_region_panel_t017 import (OUT as PANEL,MODES,guard,read,write,seal,generate,observed,
                                     Surface,CenterSurface)
from .test_dense_rim_t017 import topology,sample,displacement
from .region_keep_t017 import predict
from .check_region_panel_t017 import check

OUT = PANEL.parent.parent/'E066'/'frame1'


def reframe(args,seed):
    m,initial,(v,f),(w,g),i,prior,pose,stop = args
    rng = np.random.default_rng(seed)
    def frame():
        q = np.eye(4)
        q[:3,:3] = Rotation.random(random_state=rng).as_matrix()
        q[:3,3] = rng.uniform(-30,30,3)
        return q
    u,l = frame(),frame()
    def transform(p):
        return l@p@np.linalg.inv(u)
    upper,lower = (apply(u,v),f),(apply(l,w),g)
    local = copy(m)
    local.up = apply(u,m.up)
    local.un = m.un@u[:3,:3].T
    local.lower = CenterSurface(Surface(*lower))
    return (local,transform(initial),upper,lower,i,transform(prior),transform(pose),stop),u,l


def trial(args,baseline,seed):
    guard()
    m,_,(v,f),_,i,prior,pose,_ = args
    t = time.monotonic()
    q,info = predict(*args)
    elapsed = time.monotonic()-t
    other,u,l = reframe(args,seed)
    alt,second = predict(*other)
    restored = np.linalg.inv(l)@alt@u
    # Synthetic reference and the archived decision are used only here.
    after = displacement(m.up,q,np.eye(4))
    error = displacement(m.up,q,restored)
    match = (after==baseline['after'] and m.evaluate(q)[0]==baseline['stats'])
    tri,_,good,_ = topology(v,f[:len(f)//2])
    dense = copy(m)
    dense.up,dense.un = sample(tri,good,[6601,i],4096)
    dense.mask = np.ones(4096,bool)
    truth = dense.evaluate(np.eye(4))[1]
    def metrics(p):
        guard()
        a,c,_ = dense.evaluate(p)
        return dict(rmse=displacement(dense.up,p,np.eye(4)),tp=int((c&truth).sum()),
                    fp=int((c&~truth).sum()),fn=int((~c&truth).sum()),depth=a['depth_mm'])
    return dict(match=match,decision=info,reframed=second,error=error,seconds=elapsed,
                e045=metrics(pose),e061=metrics(prior),selected=metrics(q))


def run():
    guard()
    assert seal(PANEL)['sha256']=='a3de14a7848018fbd4397a0edaa893019529c4af20d05c9f284949516af12aa2'
    assert check()
    OUT.mkdir(parents=True)
    for j,(name,_,args) in enumerate(generate(),1):
        guard()
        if args is None:
            continue
        for k,mode in enumerate(MODES):
            guard()
            ref = read(PANEL/name/(mode+'.json'))['decision']
            if not ref:
                continue
            d = OUT/name
            d.mkdir(exist_ok=True)
            write(d/(mode+'.json'),trial(observed(args,mode),ref,6602+2*j+k))
        if j%6==0:
            print('source',j)
    meta = seal(OUT)
    assert meta['n']==24
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
