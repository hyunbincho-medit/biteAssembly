"""E038 unit tests and fixed synthetic paired ablation without scan inputs."""
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from . import mutual_t017 as model, moderate_t017
from .test_rank_noise_t017 import guard, ridges
from .test_ridges_t017 import CenterSurface, Surface


def flat(period):
    m,low,ln = ridges(period,True)
    m.area = 140.
    low[:,2] *= .3
    m.up[:,2] = (m.up[:,2]-.1)*.3+.1
    for normals in (m.un,ln):
        normals[:,:2] *= .3
        normals /= np.linalg.norm(normals,axis=1,keepdims=True)
    w = len(np.arange(-23.,23.1,.4))
    i = np.arange(len(low)).reshape(-1,w)[:-1,:-1].ravel()
    f = np.vstack([np.column_stack([i,i+1,i+w+1]),np.column_stack([i,i+w+1,i+w])])
    m.lower = CenterSurface(Surface(low,f))
    return m,low,ln


def test_seeds():
    guard()
    m,low,ln = flat(4.)
    shift = [0.,0.,1.]
    def run(r,t):
        return np.array(model.starts((m.up+shift)@r.T+t,m.un@r.T,-m.un@r.T,
                                       low@r.T+t,ln@r.T,guard))
    base = run(np.eye(3),np.zeros(3))
    assert base.shape==(3,3)
    for r in Rotation.random(8,random_state=38).as_matrix():
        np.testing.assert_allclose(base@r.T,run(r,[-3.,4.,10.]),atol=1e-10)
    assert not model.starts(m.up,m.un,-m.un,low,ln*0,guard)
    points = np.array([[0.,0.,0.],[.1,0.,0.],[2.,0.,0.]])
    target = np.array([[1.,0.,0.],[3.,0.,0.]])
    hit = model.reciprocal(model.cKDTree(points),target,np.array([0,0,1]),np.array([1.,0.,0.]))
    assert hit.tolist()==[True,False,True]


def cases(period,counts):
    guard()
    m,low,ln = flat(period)
    for radius in (3.5,4.5,5.5):
        for theta in (np.arange(12)+.25)*np.pi/6:
            guard()
            a,b = np.eye(4),np.eye(4)
            a[:3,3] = [radius*np.cos(theta),radius*np.sin(theta),-.9]
            b[:3,3] = [*a[:2,3],1.]
            orig,info = moderate_t017.propose(m,low,ln,a,b,guard)
            counts[info['action']] += 1
            if info['action'] not in ('moderate','unchanged'):
                assert np.array_equal(orig,b)
                yield m,low,ln,a,b


def paired(period):
    totals,stats = Counter(),Counter()
    for job in cases(period,totals):
        result = model.propose(*job,guard)
        ablation = model.propose(*job,guard,mutual=False)
        mesh,_,_,start,prior = job
        old = model.displacement(mesh.up,prior,np.eye(4))
        for name,(p,info) in zip(('mutual','one_way'),(result,ablation)):
            stats[name,info['action']] += 1
            if info['action']!='ranked':
                assert np.array_equal(p,prior)
                continue
            assert model.displacement(mesh.up,p,start)<=6
            new = model.displacement(mesh.up,p,np.eye(4))
            stats[name,'better'] += int(new<old)
            stats[name,'worse'] += int(new>old)
            stats[name,'rescued'] += int(old>5>=new)
            stats[name,'new'] += int(old<=5<new)
    assert sum(totals.values())==36
    print(period,dict(totals),dict(stats),flush=True)


if __name__=='__main__':
    test_seeds()
    for period in (4.,5.):
        paired(period)
