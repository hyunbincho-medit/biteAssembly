"""E072. Attribute reverse warnings without using the injected site for prediction."""
from trimesh.triangles import closest_point
import numpy as np
from bitedata.refine import apply
from .test_reverse_holdout_t017 import (OUT as PREV,SOURCE,SITES,HEIGHTS,read,guard,seal,
                                        write,candidates,crop,perturb,predict)
from .reverse_depth_t017 import vertices,Surface,StableFace,screen
from .test_spike_t017 import displacement

OUT = PREV.parent.parent/'E072'/'cause1'


def jobs():
    for name,_,args in candidates():
        if not (PREV/name).is_dir():
            continue
        local = crop(args,'negative')
        for i,site in enumerate(SITES):
            for height in HEIGHTS:
                guard()
                key = name+f'/{i}-{height}.json'
                job,apex = perturb(local,site,height)
                ref = read(PREV/key)
                q,info = predict(*job)
                assert info==ref['info'] and displacement(job[0].up,q,np.eye(4))==ref['selected']['rmse']
                yield key,job,local,q,apex,ref


def evidence(job,original,q,apex,ref):
    upper,lower = job[2:4]
    surf = StableFace(Surface(*upper))
    x,n = vertices(*lower)
    p = apply(np.linalg.inv(q),x)
    d,j = surf.closest(p)
    a = surf.n[j]
    s = ((surf.tri[j,0]-p)*a).sum(1)
    bad = (d<=2)&surf.good[j]&((n@q[:3,:3]*a).sum(1)<=-.5)&(s>.5)
    assert int(bad.sum())==ref['reverse']['screen']['deep']
    v,f = upper
    used = v[np.unique(f)]
    rows = []
    for i in np.flatnonzero(bad):
        guard()
        diff = p[i]-closest_point(surf.tri,np.repeat(p[i,None],len(f),axis=0))
        assert abs(np.linalg.norm(diff,axis=1).min()-d[i])<1.e-7
        # Original fixture has a rectangular footprint; x,y are in the upper frame.
        outside = ((p[i,:2]<used[:,:2].min(0))|(p[i,:2]>used[:,:2].max(0))).any()
        rows.append(dict(outside=bool(outside),offset=float(np.linalg.norm(x[i,:2]-apex[:2])),
                         cosine=float(s[i]/d[i]),depth=float(s[i]),distance=float(d[i])))
    return dict(points=rows,control=screen(upper,original[3],q,guard))


def run():
    guard()
    assert seal(PREV)==read(PREV/'done.json') and seal(PREV)['sha256']=='0ec60c4d39cba8f31c700ccbc0013bc51bfb84edbe7ec999bc0660e7733b487c'
    OUT.mkdir(parents=True)
    for key,*data in jobs():
        dest = OUT/key
        dest.parent.mkdir(exist_ok=True)
        write(dest,evidence(*data))
    meta = seal(OUT)
    assert meta['n']==24
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
