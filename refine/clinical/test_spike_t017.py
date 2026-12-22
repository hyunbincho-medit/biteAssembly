"""E069. Challenge post-ranking decisions with a local defect on the lower scan."""
from copy import copy
import numpy as np
from bitedata.refine import apply
from .test_region_keep_t017 import (OUT as PREV,guard,generate,observed,read,write,seal,
                                    Surface,CenterSurface,displacement,predict)
from .test_region_panel_t017 import first
from .surface import topology

OUT = PREV.parent.parent/'E069'/'spike1'
SITES = [(-5.,-3.),(-5.,1.),(-1.,-1.),(-1.,3.),(3.,-3.),(3.,1.),(7.,-1.),(7.,3.)]
HEIGHTS = (.32,.95)
SOURCES = ('3.125-0.105-34','3.175-0.15-34')


def perturb(args,site,height):
    mesh,initial,upper,(v,f),i,prior,pose,stop = args
    d2 = ((v[:,:2]-site)**2).sum(1)
    w = v.copy()
    w[:,2] += height*np.exp(-.5*d2/.32**2)
    m = copy(mesh)
    m.lower = CenterSurface(Surface(w,f))
    assert d2.min()<1.e-12 and np.any(f==d2.argmin())
    return (m,initial,upper,(w,f),i,prior,pose,stop),w[d2.argmin()]


def cases(sources=SOURCES,sites=SITES,heights=HEIGHTS):
    for name,_,args in generate():
        if name not in sources:
            continue
        local = observed(args,'flat')
        for j,site in enumerate(sites):
            for height in heights:
                guard()
                yield name,f'{j}-{height}',*perturb(local,site,height)


def apex_depth(upper,q,point):
    # Independent exhaustive triangle check only at the imposed apex.
    from trimesh.triangles import closest_point
    tri,n,good,_ = topology(*upper)
    p = apply(np.linalg.inv(q),point[None,:])[0]
    diff = p-closest_point(tri,np.repeat(p[None,:],len(tri),axis=0))
    j = np.linalg.norm(diff,axis=1).argmin()
    if not good[j] or np.linalg.norm(diff[j])>2:
        return None
    return float(-diff[j]@n[j])


def trial(args,apex,fn=predict):
    guard()
    a = first(args)
    row = dict(base=a['action'])
    if row['base']!='keep':
        return row,None
    q,info = fn(*args)
    m,_,upper,_,_,prior,pose,_ = args
    def metrics(p):
        guard()
        stats = m.evaluate(p)[0]
        return dict(apex=apex_depth(upper,p,apex),forward=stats['depth_mm'],
                    rmse=displacement(m.up,p,np.eye(4)),contact=stats['contact_mm2'])
    row.update(info=info,selected=metrics(q),old=metrics(pose),prior=metrics(prior))
    return row,q


def run():
    guard()
    assert seal(PREV)==read(PREV/'done.json') and seal(PREV)['sha256']=='a5f87bdf7cd1a7692d91f8eb6109dc15595f0848dbe614f0168892284b93e22d'
    OUT.mkdir(parents=True)
    for j,(name,key,args,apex) in enumerate(cases(),1):
        d = OUT/name
        d.mkdir(exist_ok=True)
        write(d/(key+'.json'),trial(args,apex)[0])
        if j%8==0:
            print('saved',j)
    meta = seal(OUT)
    assert meta['n']==32
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
