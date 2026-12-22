"""E054. Independent dense segment distances for E053 synthetic losses only."""
import numpy as np
from bitedata.refine import apply
from trimesh.triangles import closest_point
from .test_open_edge_t017 import OUT as SOURCE, proposals, observed, guard, read, seal, write, perimeter, explain

OUT = SOURCE.parent.parent/'E054'/'reason1'


def inspect(args,alt):
    m,_,_,lower,_,prior,_,stop = args
    v,f = lower
    lost = m.evaluate(prior)[2]&~m.evaluate(alt)[2]
    accepted,_ = explain(m,lower,alt,lost,stop)
    i,j,face = perimeter(v,f)
    p = apply(alt,m.up[lost])
    u = m.un[lost]@alt[:3,:3].T
    near,index = m.lower.closest(p)
    a,b = v[i],v[j]
    t = b-a
    s = ((p[:,None]-a)*t).sum(2)/(t*t).sum(1)
    dist = np.linalg.norm(p[:,None]-a-np.clip(s,0,1)[:,:,None]*t,axis=2)
    k = dist.argmin(1)
    d = dist.min(1)
    n = m.lower.n[face[k]]
    aligned = (n*u).sum(1)<=-.5
    outward = (np.cross(t[k],n)*(p-a[k])).sum(1)>=0
    on = np.isin(index,face)
    opp = (m.lower.n[index]*u).sum(1)<=-.5
    inside = near<=2
    incident = inside&on&opp
    valid = (d<=6)&aligned&(incident | (~inside&outward))
    assert np.array_equal(valid,accepted[lost])
    # Check actual nearest foot on the boundary, even for vertex ties.
    foot = closest_point(m.lower.tri[index],p)
    vertex = np.min(np.linalg.norm(foot[:,None]-a,axis=2),axis=1)<=1e-8
    rim = (abs(near-d)<=1e-8)&inside
    fail = ~valid
    checks = dict(lost=np.ones(len(p),bool),miss=fail,far=fail&(d>6),tilt=fail&~aligned,
                  inward=fail&~inside&~outward,close=fail&inside,not_edge=fail&inside&~on,
                  rim=fail&rim,corner=fail&rim&vertex,opposed=fail&inside&opp,
                  face_invalid=fail&inside&~m.lower.good[index])
    return {name:int(x.sum()) for name,x in checks.items()}


def run():
    guard()
    assert seal(SOURCE)==read(SOURCE/'done.json')==dict(n=18,sha256='a64b70091ad5d3a93e9926dca129b01ad822d98f9f571eaef6b59c8285815f32')
    OUT.mkdir(parents=True)
    for key,args,alt,_ in proposals():
        d = OUT/key
        d.mkdir()
        for mode in ('cut','oblique'):
            guard()
            row = inspect(observed(args,mode),alt)
            ref = read(SOURCE/key/(mode+'.json'))
            assert row['lost']==ref['loss'] and row['miss']==ref['loss']-ref['explained']
            write(d/(mode+'.json'),row)
    meta = seal(OUT)
    assert meta['n']==6
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
