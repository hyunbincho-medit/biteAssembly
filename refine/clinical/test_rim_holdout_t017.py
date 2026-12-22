"""E093. New synthetic profiles, exact L0, L1 and matched boundary controls."""
from unittest.mock import patch
import numpy as np
from .test_rim_envelope_t017 import tilt,flat,ROOT,read,seal,write,guard,study
from .test_rim_fallback_t017 import OUT as PREV,REF,PREV as PRIOR
from .rim_fallback_t017 import propose,first,translate

OUT = ROOT/'E093/holdout1'
H = '2fa1a347415f426c94687659bf5afec86786b291a840f4601352bcf756623bac'
SHAPES = ((3.49,.125),(4.07,.105))
SITES = ((-6.2,1.8),(-3.8,-3.),(-.2,2.6),(1.4,-2.2),(3.8,1.4),(6.2,-1.),(9.,1.),(11.8,-1.8))


def panel():
    for k,(period,amp) in enumerate(SHAPES):
        guard()
        m,_,_,upper,lower = tilt.fixture(period,k,amp)
        eye = np.eye(4)
        initial = (m,eye,upper,lower,k,eye,eye,guard)
        for mode,job in [('full',initial),('cut',tilt.observed(initial,'wavy'))]:
            for i,site in enumerate(SITES):
                h = (.505,.565)[(i//2+k)%2]
                args,apex = tilt.perturb(job,site,h)
                for b,tag in enumerate(('L0','L1','tilt','lateral')):
                    idx = 8*k+i
                    q = np.eye(4)
                    if b==1:
                        q[2,3] = -.1
                    if b>=2:
                        sign = (-1)**(k+i)
                        other = (-1)**(i//2)
                        angle,offset,z = (.45,.045,-.23) if b==2 else (.85,.18,-.26)
                        q[:3,:3] = tilt.Rotation.from_euler('xy',[sign*angle,other*angle],degrees=True).as_matrix()
                        q[:3,3] = [sign*offset,-other*offset/2,z]
                    yield mode+'_'+tag,f'{k}-{i}-{h}.json',(args[0],q,*args[2:]),apex,9300+idx,4001+4*idx+b


def trial(job,apex,seed,j):
    guard()
    m = flat.sampled(job,seed)
    q,up,low = job[1:4]
    result,action = translate(m,up,low,q,guard)
    block = bool(result and first.possible(up,low,result['selected'],guard))
    with patch.object(study,'propose',propose):
        row = study.trial(job,apex,seed,j)
    poses = dict(base=q,shift=result.get('selected',q))
    row['control'] = dict(action=action,block=block,metrics=flat.evaluate(job,poses,apex,[83002,j]),
                          full={k:flat.displacement(m.up,p,np.eye(4)) for k,p in poses.items()})
    return row


def run():
    guard()
    for d,n,h in ((PREV,24,H),(PRIOR,216,REF)):
        assert read(d/'done.json')==seal(d)==dict(n=n,sha256=h)
    OUT.mkdir(parents=True)
    for tag,name,job,apex,seed,j in panel():
        guard()
        (OUT/tag).mkdir(exist_ok=True)
        write(OUT/tag/name,trial(job,apex,seed,j))
    meta = seal(OUT)
    assert meta['n']==128
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__' and __debug__:
    run()
