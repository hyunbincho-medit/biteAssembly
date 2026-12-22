"""Synthetic controls, frame changes and paired E035/E036 ridge probes."""
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from . import normal_rank_t017 as rank
from .test_ridges_t017 import ridges, original, eligible, propose as interleave


def test_seeds():
    m,v,n = ridges(4., True)
    p = m.up + [3.,0.,1.45]
    normals = -m.un
    def run(r,t):
        return np.array(rank.seeds(p@r.T+t, m.un@r.T, normals@r.T, v@r.T+t, n@r.T, lambda:None))
    base = run(np.eye(3),np.zeros(3))
    assert base.shape==(3,3)
    for r in Rotation.random(8,random_state=36).as_matrix():
        np.testing.assert_allclose(base@r.T,run(r,[10.,-2.,5.]),atol=1e-10)
    for bad in (np.zeros_like(n),-n):
        assert rank.seeds(p,m.un,normals,v,bad,lambda:None)==[]
    assert rank.seeds(p,m.un,normals*0.,v,n,lambda:None)==[]
    def stop():
        raise SystemExit(75)
    try:
        rank.seeds(p,m.un,normals,v,n,stop)
    except SystemExit as error:
        assert error.code==75
    else:
        raise AssertionError('ignored guard')


def test_conflict():
    p = np.zeros((100,3))
    a,b,c = np.eye(4),np.eye(4),np.eye(4)
    b[0,3] = 1.
    c[0,3] = 3.
    def decide(area):
        return rank.select(p,a,[((area,100,-3.),c),((120.,100,-1.),b)])
    assert decide(108.)[0] is b
    c[0,3] += .01
    assert decide(108.)[1]=='conflict' and decide(108.)[0] is a
    assert decide(107.99)[0] is b
    assert rank.select(p,a,[])[1]=='rejected'
    assert rank.select(p,a,[((120.,100,-1.),b)]*2)[1]=='conflict'


def probe(period,irregular,area,phase):
    m,v,n = ridges(period,irregular)
    m.area = area
    stats = Counter()
    for radius in (3.,5.):
        for a in (np.arange(12)+phase)*np.pi/6:
            start,prior = np.eye(4),np.eye(4)
            prior[:3,3] = [radius*np.cos(a),radius*np.sin(a),1.45]
            start[:3,3] = [*prior[:2,3],-1.65]
            if not eligible(m.evaluate(start)[0],m.evaluate(prior)[0]):
                stats['outside'] += 1
                continue
            if not np.array_equal(original(m,v,n,start,prior)[0],prior):
                stats['E019'] += 1
                continue
            stats['entered'] += 1
            old = rank.displacement(m.up,prior,np.eye(4))
            rescued = []
            for name,algorithm in [('E035',interleave),('E036',rank.propose)]:
                p,info = algorithm(m,v,n,start,prior,lambda:None)
                action = info['action']
                stats[name+'_'+action] += 1
                if action in ('ranked','interleave'):
                    s,mask,_ = m.evaluate(p)
                    assert s['contact_mm2']>=100 and s['suspected_mm2']==0 and mask.sum()>=18
                    assert rank.rotation_angle(start,p)<=12 and rank.displacement(m.up,start,p)<=8
                else:
                    assert np.array_equal(p,prior)
                e = rank.displacement(m.up,p,np.eye(4))
                stats[name+'_worse'] += int(e>old+1e-8)
                stats[name+'_new'] += int(old<=5<e)
                rescued.append(int(e<=5<old))
            stats['rescued_'+str(rescued[0])+str(rescued[1])] += 1
    assert stats['outside']+stats['E019']+stats['entered']==24
    print(period,irregular,area,phase,dict(stats),flush=True)


if __name__=='__main__':
    test_seeds()
    test_conflict()
    for args in [(4.,True,140.,0.),(4.,True,105.,0.),(4.,True,140.,.5),
                 (5.,True,140.,.5),(6.,True,140.,.5),(4.,False,140.,.5)]:
        probe(*args)
