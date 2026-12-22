"""E073. Paired replay of the failed gate and independent new defect settings."""
import numpy as np
from .test_reverse_cause_t017 import OUT as CAUSE,jobs,guard,read,seal,write,predict
from .test_reverse_depth_t017 import PREV as SPIKE,OUT as REVERSE,cases,accepted,reframe,displacement
from .test_reverse_holdout_t017 import OUT as HOLD
from .test_spike_t017 import trial
from .aligned_depth_t017 import screen

OUT = CAUSE.parent.parent/'E073'/'angle1'
SOURCES = ('3.14-0.13-34','3.16-0.105-34')
SITES = ((-4.6,-1.8),(.2,2.6),(5.4,-.2))
HEIGHTS = (.3,1.)


def inputs():
    for key,job,_,q,_,ref in jobs():
        yield 'failure',key,job,q,ref,ref['reverse']['screen']
    for name,key,job,_ in cases():
        path = name+'/'+key+'.json'
        r = read(SPIKE/path)
        if not accepted(r):
            continue
        q,info = predict(*job)
        assert info==r['info'] and displacement(job[0].up,q,np.eye(4))==r['selected']['rmse']
        yield 'first',path,job,q,r,read(REVERSE/path)['candidate']['screen']
    for name,key,job,apex in cases(SOURCES,SITES,HEIGHTS):
        r,q = trial(job,apex,predict)
        yield 'fresh',name+'/'+key+'.json',job,q,r,None


def run():
    guard()
    for root,h in ((CAUSE,'9d2e6119de4468e0b36af8344d3d16fb25e4b00835a3ccae709585128030a066'),
                   (HOLD,'0ec60c4d39cba8f31c700ccbc0013bc51bfb84edbe7ec999bc0660e7733b487c'),
                   (SPIKE,'f2324b7d8c3a3956f124f627ae76cfc8b66af1ed48fb64f502a82cad81c84130'),
                   (REVERSE,'d68cd92bfd4b1456505259552c11dd90ba80c21432965b2c09acd4d450eb17ba')):
        assert seal(root)==read(root/'done.json') and seal(root)['sha256']==h
    OUT.mkdir(parents=True)
    for j,(group,key,job,q,ref,old) in enumerate(inputs(),1):
        guard()
        folder = OUT/group
        folder.mkdir(exist_ok=True)
        row = dict(accepted=accepted(ref),base=ref['base'])
        if accepted(ref):
            a = screen(*job[2:4],q,guard)
            alt,u,l = reframe(job,7301+j)
            b = screen(*alt[2:4],l@q@np.linalg.inv(u),guard)
            if old:
                assert old['deep']==a['deep']+a['oblique'] and old['valid']==a['valid']
            row.update(first=a,second=b,apex=ref['selected']['apex'])
        write(folder/key.replace('/','_'),row)
        if j%12==0:
            print('saved',j)
    meta = seal(OUT)
    assert meta['n']==67
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
