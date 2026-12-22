"""E063 diagnostic. Fresh area samples, comparing E045, E061 and first challenger."""
from copy import copy
import numpy as np
from bitedata.refine import apply
from .test_selective_rim_t017 import OUT as SOURCE,guard,write,seal,read,inputs,displacement
from .paired_veto_t017 import topology,sample,Surface,StableFace,refine,search
from .dual_rim_t017 import classify
from .anchor_t017 import rotation_angle

OUT = SOURCE.parent.parent/'E063'/'dense1'


def challenger(args,b):
    m,initial,upper,lower,i,prior,pose,stop = args
    tri,_,good,_ = topology(*upper)
    x,u = sample(tri,good,[4105,i],8192)
    surf = StableFace(Surface(*lower))
    near = np.zeros(len(x),bool)
    for p in (prior,pose):
        guard()
        near |= surf.closest(apply(p,x))[0]<=2
    j = np.flatnonzero(near)[:512]
    chosen = next(t for t in b['trials'] if t['veto'])
    options = search(x[j],u[j],surf,prior,chosen['phase'],stop)
    score,start = options[chosen['rank']]
    assert score==chosen['score']
    q = refine(x[j],u[j],surf,start,stop)
    assert q is not None
    stats,_,valid = m.evaluate(q)
    lost = m.evaluate(prior)[2]&~valid
    missing = int((lost&~classify(m,lower,q,lost,stop)).sum())
    return q,dict(loss=int(lost.sum()),unresolved=missing,stats=stats,
                  angle=rotation_angle(initial,q),motion=displacement(m.up,initial,q))


def measure(args,b,ref):
    guard()
    m,_,(v,f),_,i,prior,pose,_ = args
    q,info = challenger(args,b)
    selected = q if ref['action']=='rescue' else prior
    assert displacement(m.up,selected,np.eye(4))==ref['after']
    assert m.evaluate(selected)[0]==ref['geometry']
    # Evaluate only the near layer of the two-layer synthetic upper, after pose freeze.
    tri,_,good,_ = topology(v,f[:len(f)//2])
    dense = copy(m)
    dense.up,dense.un = sample(tri,good,[6301,i],4096)
    dense.mask = np.ones(4096,bool)
    truth = dense.evaluate(np.eye(4))[1]
    def counts(p):
        guard()
        stats,c,valid = dense.evaluate(p)
        return dict(rmse=displacement(dense.up,p,np.eye(4)),valid=int(valid.sum()),
                    tp=int((truth&c).sum()),fp=int((~truth&c).sum()),fn=int((truth&~c).sum()),
                    pen=int(round(stats['suspected_mm2']*4096/dense.area)),depth=stats['depth_mm'])
    a,c = counts(pose),counts(q)
    return dict(action=ref['action'],info=info,base=a,selected=c if selected is q else counts(prior),rival=c)


def run():
    guard()
    assert seal(SOURCE)==read(SOURCE/'done.json')==dict(n=105,sha256='fd1e03819313c2b83151214cf3399cbcbcb1a2affffda23b0910d69280007435')
    OUT.mkdir(parents=True)
    for mode,key,args,a,b,r in inputs():
        guard()
        if not b['veto']:
            continue
        ref = read(SOURCE/mode/(key+'.json'))
        assert ref['action'] in ('rollback','rescue') and a['action']=='keep'
        d = OUT/mode
        d.mkdir(exist_ok=True)
        write(d/(key+'.json'),measure(args,b,ref))
    meta = seal(OUT)
    assert meta['n']==10
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
