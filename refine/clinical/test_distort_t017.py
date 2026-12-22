"""New synthetic mismatch panel. No load of scan files or patient data."""
import numpy as np
from scipy.spatial.transform import Rotation
from bitedata.refine import apply
from .test_replace_t017 import OUT as SOURCE, panels, guard, seal, replace, displacement
from .check_replace_t017 import eligible
from .rigid_vote_t017 import decide, StableFace
from .surface import Surface, topology
from .replicate_t017 import sample

OUT = SOURCE.parent/'distort1'
REFERENCE = '5ec3042e597170583310c0c53441f5c9c53171c921fc1017f56e5ec3d2ceb2f3'
PERIODS = (3.15,3.55,4.15,4.55)


def deform(points,amp,normals=None):
    x,y,_ = points.T
    if normals is not None:
        dx = .45*amp*np.cos(.45*x)*np.cos(.7*y)
        dy = -.7*amp*np.sin(.45*x)*np.sin(.7*y)
        normals[:,:2] -= normals[:,2,None]*np.column_stack([dx,dy])
        normals /= np.linalg.norm(normals,axis=1)[:,None]
    points[:,2] += amp*np.sin(.45*x)*np.cos(.7*y)


def fixture(period,flip,amp):
    guard()
    m,v,n = panels.probe.flat(period)
    deform(m.up,amp,m.un)
    m.up += np.random.default_rng(4501).normal(0,.02,m.up.shape)
    rng = np.random.default_rng(4502)
    counts = (200,550) if flip else (550,200)
    ids = np.concatenate([rng.choice(np.flatnonzero(mask),count,replace=False)
                          for mask,count in zip((v[:,0]<0,v[:,0]>=0),counts)])
    tri = m.lower.tri
    low,f = np.unique(tri.reshape(-1,3),axis=0,return_inverse=True)
    f = f.reshape(-1,3)
    x,y,_ = tri.mean(1).T
    g = f[(abs(x)<=14)&(abs(y)<=5),::-1]
    high = low+[0.,0.,.1]
    deform(high,amp)
    high = (np.vstack((high,high+[0.,0.,7.])),np.vstack((g,g+len(high))))
    return m,v[ids],n[ids],high,(low,f)


def evaluate(mesh,initial,upper,lower,i,prior,pose,guard):
    guard()
    tri,_,good,_ = topology(*upper)
    if not good.any():
        return prior,dict(action='sparse',n=0)
    x,u = sample(tri,good,[4503,i],8192)
    target = StableFace(Surface(*lower))
    ds = [target.closest(apply(q,x))[0] for q in (prior,pose)]
    j = np.flatnonzero(np.minimum(*ds)<=2)[:2048]
    if len(j)<50:
        return prior,dict(action='sparse',n=len(j))
    args = x[j],u[j],target,pose,prior,guard
    vote = decide(*args)
    if vote['keep']:
        result,info = pose,dict(action='keep')
    elif vote['first']['keep']:
        result,info = replace(mesh,initial,*args)
    else:
        result,info = prior,dict(action='rejected')
    return result,dict(**info,vote=vote,n=len(j))


def trial(data,i):
    guard()
    m,low,n,upper,lower = data
    radius = (3.5,4.5,5.5)[i//12]
    theta = (i%12+.15)*np.pi/6
    a = np.eye(4)
    a[:3,:3] = Rotation.from_euler('xyz',[-1.4,.8,.6],degrees=True).as_matrix()
    a[:3,3] = [radius*np.cos(theta),radius*np.sin(theta),-.9]
    b = a.copy()
    b[2,3] = 1.
    job = m,low,n,a,b
    orig,info = panels.probe.moderate_t017.propose(*job,guard)
    if info['action'] in ('moderate','unchanged'):
        return dict(stage='outside')
    assert np.array_equal(orig,b)
    p,decision = panels.model.propose(*job,guard)
    if decision['action']!='ranked':
        return dict(stage=decision['action'])
    result,details = evaluate(m,a,upper,lower,500+i,b,p,guard)
    old,new,after = [displacement(m.up,q,np.eye(4)) for q in (b,p,result)]
    return dict(stage='ranked',old=old,new=new,after=after,**details)


def run():
    guard()
    assert seal(SOURCE)==dict(n=34,sha256=REFERENCE) and eligible()
    OUT.mkdir()
    for period in PERIODS:
        for flip in (0,1):
            for amp in (0.,.12):
                guard()
                data = fixture(period,flip,amp)
                d = OUT/f'{period}-{flip}-{amp}'
                d.mkdir()
                for i in range(36):
                    panels.write(d/f'{i:02}.json',trial(data,i))
        print('completed',period)
    meta = seal(OUT)
    assert meta['n']==576
    panels.write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
