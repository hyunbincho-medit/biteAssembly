"""E087. Locate the source of intermittent synthetic forward depth alarms."""
import numpy as np
from trimesh.triangles import closest_point
from bitedata.refine import apply
from .test_face_audit_t017 import (OUT as PRIOR,SOURCE,ROOT,panel,flat,guard,
                                  seal,write,read,propose,topology,sample)
from .stable_face_t017 import StableFace

OUT = ROOT/'E087/feature1'
REF = '7d75dfe94044f11b5c43f1476ecd1abf81f6db7060c7191b4348c23114cc6e51'


def replay():
    guard()
    for path,n,h in [(PRIOR,24,REF),(SOURCE,158,'ffcdc62700f02a8d80d7ac03dc5506ea24add8ee88d18717854f47f77aeffbe9')]:
        assert read(path/'done.json')==seal(path)==dict(n=n,sha256=h)
    for tag,name,job,apex,seed,j in panel():
        guard()
        if not (PRIOR/tag/name).is_file():
            continue
        src = read(SOURCE/tag/name)
        m = flat.sampled(job,seed)
        result,action = propose(m,job[2],job[3],job[1],guard)
        p = result['selected']
        assert action==src['action'] and flat.displacement(m.up,p,np.eye(4))==src['full']['selected']
        yield tag,name,job,p,apex,j,src,read(PRIOR/tag/name)


def study(job,p,apex,seed,size):
    guard()
    v,f = job[2]
    w,g = job[3]
    tri,_,mask,_ = topology(v,f[:len(f)//2])
    x,n = sample(tri,mask,seed,size)
    x,n = apply(p,x),n@p[:3,:3].T
    surf = job[0].lower
    d,j = surf.closest(x)
    z = surf.n[j]
    depth = ((surf.tri[j,0]-x)*z).sum(1)
    bad = (depth>.5)&(d<=2)&surf.good[j]&((z*n).sum(1)<=-.5)
    if not bad.any():
        return dict(count=0,peak=0.)
    _,k = StableFace(surf).closest(x[bad])
    a = closest_point(surf.tri[j[bad]],x[bad])
    vertex = np.linalg.norm(a[:,None]-surf.tri[j[bad]],axis=2).min(1)<1e-8
    edges = np.sort(np.stack([g,np.roll(g,1,axis=1)],axis=-1).reshape(-1,2),axis=1)
    edges,count = np.unique(edges,axis=0,return_counts=True)
    rim = np.unique(edges[count==1])
    rimpoint = np.min(np.linalg.norm(a[:,None]-w[rim],axis=2),axis=1)<1e-8
    return dict(count=int(bad.sum()),peak=float(depth[bad].max()),
                vertex=int(vertex.sum()),rim=int(rimpoint.sum()),
                oblique=int((depth[bad]<d[bad]*np.sqrt(.5)).sum()),
                switched=int((j[bad]!=k).sum()),near=int((np.linalg.norm(a-apex,axis=1)<1).sum()),
                dist=[float(d[bad].min()),float(d[bad].max())])


def run():
    guard()
    OUT.mkdir(parents=True)
    for tag,name,job,p,apex,j,src,prior in replay():
        a = study(job,p,apex,[83002,j],4096)
        b = study(job,p,apex,[8602,j],16384)
        assert a['peak']==src['metrics']['selected']['forward'] and b['peak']==prior['independent']
        (OUT/tag).mkdir(exist_ok=True)
        write(OUT/tag/name,dict(first=a,second=b))
    meta = seal(OUT)
    assert meta['n']==24
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__' and __debug__:
    run()
