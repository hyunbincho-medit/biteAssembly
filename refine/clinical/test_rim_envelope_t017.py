"""E091. Paired complete and cropped lower surfaces, same upper, perturbation and draw."""
import numpy as np
from unittest.mock import patch
from .test_quartile_relief_t017 import tilt,flat,ROOT,read,write,seal,guard
from .test_forward_feature_t017 import replay
from . import test_interior_fit_t017 as study
from .rim_envelope_t017 import possible,propose

OUT = ROOT/'E091/envelope1'
SHAPES = ((3.28,.115),(3.86,.085))
SITES = ((-5.8,1.4),(-3.4,-2.6),(-1.4,2.2),(1.8,-1.8),(4.6,3.),(6.6,-.6),(9.4,.2),(11.,-2.2))


def unit():
    guard()
    x,y = np.meshgrid(np.arange(9.),np.arange(9.))
    v = np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
    j = np.arange(len(v)).reshape(9,9)[:-1,:-1].ravel()
    f = np.vstack([np.column_stack([j,j+1,j+10]),np.column_stack([j,j+10,j+9])])
    for z,want in [(-.6,True),(-.4,False),(-3.,False)]:
        for g in [f,f[::-1],f[np.random.default_rng(9100).permutation(len(f))]]:
            assert possible((v+[0.,0.,z],f[:,::-1]),(v,g),np.eye(4),guard)==want


def panel():
    observed = tilt.observed
    for mode in ('cut','full'):
        def select(job,kind):
            return job if mode=='full' else observed(job,kind)
        with patch.object(tilt,'SHAPES',SHAPES),patch.object(tilt,'SITES',SITES), \
             patch.object(tilt,'HEIGHTS',(.49,.56)),patch.object(tilt,'observed',select):
            for j,(tag,k,i,h,job,apex,seed) in enumerate(tilt.panel(),1):
                yield mode+'_'+tag,f'{k}-{i}-{h}.json',job,apex,seed+600,j+3000


def run():
    unit()
    OUT.mkdir(parents=True)
    for tag,name,job,p,_,j,_,_ in replay():
        guard()
        up,(v,f) = job[2:4]
        alt,u,l = flat.reframe(job,91001+j)
        row = [possible(up,(v,g),p,guard) for g in
               (f,f[::-1],f[np.random.default_rng(91002+j).permutation(len(f))])]
        row.append(possible(*alt[2:4],l@p@np.linalg.inv(u),guard))
        d = OUT/('prior_'+tag)
        d.mkdir(exist_ok=True)
        write(d/name,row)
    for tag,name,job,apex,seed,j in panel():
        guard()
        d = OUT/tag
        d.mkdir(exist_ok=True)
        with patch.object(study,'propose',propose):
            row = study.trial(job,apex,seed,j)
        # Compare with a separately frozen E085 translation and the original.
        from .quartile_relief_t017 import propose as translation
        m = flat.sampled(job,seed)
        result,action = translation(m,*job[2:4],job[1],guard)
        poses = dict(base=job[1],shift=result.get('selected',job[1]))
        row['control'] = dict(action=action,metrics=flat.evaluate(job,poses,apex,[83002,j]),
                              full={k:flat.displacement(m.up,p,np.eye(4)) for k,p in poses.items()})
        write(d/name,row)
    meta = seal(OUT)
    assert meta['n']==216
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__' and __debug__:
    run()
