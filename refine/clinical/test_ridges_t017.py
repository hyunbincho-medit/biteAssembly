"""Synthetic ambiguity probe, not a benchmark or a source of input poses."""
from collections import Counter
import numpy as np
from bitedata.refine import apply
from .surface import Measure, Surface
from .center_surface_t017 import CenterSurface
from .strong_t017 import propose as original
from .interleave_t017 import eligible, propose


def ridges(period,irregular=False):
    # Curved surface with repeated ridges. Identity has a 0.1 mm vertical gap.
    x,y = np.meshgrid(np.arange(-23.,23.1,.4),np.arange(-13.,13.1,.4))
    k = 2*np.pi/period
    z = .58*np.cos(k*x)+.54*np.cos(k*y)+.12*np.sin(.6*x+.8*y)
    if irregular:
        z += .46*np.cos(1.37*x+.83*y)+.35*np.sin(.95*x-1.66*y)
    v = np.column_stack((x.ravel(),y.ravel(),z.ravel()))
    w = x.shape[1]
    i = np.arange(x.size).reshape(x.shape)[:-1,:-1].ravel()
    f = np.vstack([np.column_stack([i,i+1,i+w+1]),np.column_stack([i,i+w+1,i+w])])
    n = np.stack([.58*k*np.sin(k*x)-.072*np.cos(.6*x+.8*y),
                  .54*k*np.sin(k*y)-.096*np.cos(.6*x+.8*y),np.ones_like(x)],axis=-1).reshape(-1,3)
    if irregular:
        n[:,0] += (.46*1.37*np.sin(1.37*x+.83*y)-.35*.95*np.cos(.95*x-1.66*y)).ravel()
        n[:,1] += (.46*.83*np.sin(1.37*x+.83*y)+.35*1.66*np.cos(.95*x-1.66*y)).ravel()
    n /= np.linalg.norm(n,axis=1,keepdims=True)
    m = Measure.__new__(Measure)
    sel = np.flatnonzero((abs(v[:,0])<=14)&(abs(v[:,1])<=5))
    sample = np.random.default_rng(35).choice(sel,320,replace=False)
    m.lower = CenterSurface(Surface(v,f))
    m.up = v[sample]+[0.,0.,.1]
    m.un = -n[sample]
    m.area,m.mask = 280.,np.ones(len(sample),bool)
    return m,v,n


def probe(irregular):
    for period,area in ((k,a) for k in (4.,8.) for a in (280.,140.,105.)):
        m,v,n = ridges(period,irregular)
        m.area = area
        def error(p):
            return np.sqrt(np.mean(np.sum((apply(p,m.up)-m.up)**2,axis=1)))
        counts = Counter()
        for radius in (3.,5.):
            for a in np.arange(12)*np.pi/6:
                start,prior = np.eye(4),np.eye(4)
                prior[:3,3] = [radius*np.cos(a),radius*np.sin(a),1.45]
                start[:3,3] = [*prior[:2,3],-1.65]
                if not eligible(m.evaluate(start)[0],m.evaluate(prior)[0]):
                    counts['ineligible'] += 1
                    continue
                p,_ = original(m,v,n,start,prior)
                if not np.array_equal(p,prior):
                    counts['E019'] += 1
                    counts['E019_worse'] += int(error(p)>error(prior))
                    continue
                q,info = propose(m,v,n,start,prior,lambda:None)
                counts[info['action']] += 1
                if info['action']=='interleave':
                    counts['worse'] += int(error(q)>error(p))
                    counts['new5'] += int(error(p)<=5<error(q))
                    counts['rescued5'] += int(error(q)<=5<error(p))
                    stat,mask,_ = m.evaluate(q)
                    assert stat['contact_mm2']>=100 and stat['suspected_mm2']==0 and mask.sum()>=18
                else:
                    assert np.array_equal(p,q)
        print('irregular',irregular,'period',period,'effective area',area,dict(counts),flush=True)


def test_ridges():
    probe(False)
    probe(True)


if __name__=='__main__':
    test_ridges()
