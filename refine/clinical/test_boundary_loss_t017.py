"""E052. Synthetic counterfactual only. No new candidate is selected."""
import numpy as np
from bitedata.refine import apply
from .test_consensus_t017 import cases,guard,seal,write,OUT as SOURCE,read
from .consensus_t017 import topology,sample,StableFace,Surface,search,refine
from .center_surface_t017 import CenterSurface
from .support import inspect_pose


OUT = SOURCE.parent.parent/'E052'/'boundary1'


def diagnostic(args,record,ref):
    mesh,_,upper,lower,i,prior,pose,stop = args
    guard()
    tri,_,valid,_ = topology(*upper)
    x,u = sample(tri,valid,[4105,i],8192)
    surf = StableFace(Surface(*lower))
    near = np.minimum(*[surf.closest(apply(q,x))[0] for q in (prior,pose)])<=2
    j = np.flatnonzero(near)[:512]
    t = next(z for z in record['trials'] if z['phase']==0 and z['veto'])
    s,p = search(x[j],u[j],surf,prior,0,stop)[t['rank']]
    assert s==t['score']
    best = refine(x[j],u[j],surf,p,stop)
    # Recreate the matching uncut synthetic lower triangulation from the grid.
    v = lower[0]
    cols = np.unique(v[:,0])
    w = len(cols)
    assert np.array_equal(v[:,0].reshape(w,-1)[:,0],cols)
    grid = np.arange(len(v)).reshape(w,-1).T
    a,b,c,d = [z.ravel() for z in (grid[:-1,:-1],grid[:-1,1:],grid[1:,1:],grid[1:,:-1])]
    f = np.vstack((np.stack([a,b,c],1),np.stack([a,c,d],1)))
    assert np.array_equal(f[v[f].mean(1)[:,0]>=-8],lower[1])
    full = CenterSurface(Surface(v,f))
    def inspect(surf,q):
        guard()
        _,dist,s,_,mask,_ = inspect_pose(mesh.up,mesh.un,mesh.mask,surf,q)
        return mask,mask&(dist<=.3),mask&(s<-.5)
    old,old_contact,_ = inspect(mesh.lower,prior)
    new,new_contact,deep = inspect(mesh.lower,best)
    a,_,_ = inspect(full,prior)
    b,c,d = inspect(full,best)
    lost = old&~new
    gained = new&~old
    assert old.sum()==ref['before'] and new.sum()==ref['valid']
    assert new_contact.sum()==ref['count'] and not deep.any()
    return {k:int(z.sum()) for k,z in dict(total=mesh.mask,prior=old,alt=new,loss=lost,
            gain=gained,recovered=lost&b,full_prior=a,full_alt=b,prior_contact=old_contact,
            alt_contact=new_contact,full_contact=c,full_deep=d,
            loss_outside=lost&(apply(best,mesh.up)[:,0]<-8)).items()}


def run():
    guard()
    assert seal(SOURCE)==dict(n=4,sha256='c8ee76dd05f8f614e1505512eba626555c05011ccaa95615ad2979c6ca8c9548')
    OUT.mkdir(parents=True)
    for group,key,record,args in cases():
        ref = read(SOURCE/group/(key+'.json'))
        if ref['reason']!='geometry':
            continue
        assert group=='veto1' and key.startswith('negative-')
        row = diagnostic(args,record,ref)
        (OUT/group).mkdir(exist_ok=True)
        write(OUT/group/(key+'.json'),row)
    meta = seal(OUT)
    assert meta['n']==3
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
