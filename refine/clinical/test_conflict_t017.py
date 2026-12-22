"""Paired E047 replay on the E041, E043, E045 and E046 synthetic panels."""
import json
import numpy as np
from .test_partial_t017 import guard,seal,write,change,candidates,ROOT,MODES,displacement
from .test_rigid_vote_t017 import fresh,panels,REFERENCE
from .test_phase_t017 import SOURCE,REFERENCE as FIRST
from .conflict_t017 import eligible,predict

OUT = ROOT.parent.parent/'E047'/'conflict1'


def geometry(m):
    tri = m.lower.tri
    low,f = np.unique(tri.reshape(-1,3),axis=0,return_inverse=True)
    f = f.reshape(-1,3)
    x,y,_ = tri.mean(1).T
    g = f[(abs(x)<=14)&(abs(y)<=5),::-1]
    v = low+[0.,0.,.1]
    return (np.vstack((v,v+[0.,0.,7.])),np.vstack((g,g+len(v)))),(low,f)


def vote(row):
    if 'vote' in row:
        return row['vote']['first']
    return row.get('first',row)


def base_jobs(group,folder):
    if group=='fresh':
        period,flip = folder.split('-')
        for m,b,p,action in fresh.jobs(float(period),bool(int(flip))):
            a = b.copy()
            a[2,3] = -.9
            yield m,a,b,p,action
    else:
        tag,flip,period = folder.split('-')
        gen = dict(synthetic1=panels.first.jobs,noise1=panels.second.jobs,tilt1=panels.jobs)[tag]
        for job,p,action in gen(float(period),bool(int(flip))):
            yield job[0],job[-2],job[-1],p,action


def original():
    for group,src,n,h in [('surface',SOURCE,360,FIRST),('fresh',fresh.OUT,432,REFERENCE)]:
        guard()
        assert seal(src)==dict(n=n,sha256=h)==json.loads((src/'done.json').read_text())
        for d in sorted(p for p in src.iterdir() if p.is_dir()):
            pending = {}
            for path in d.glob('*.json'):
                row = json.loads(path.read_text())
                if row['action']=='ranked' and eligible(vote(row)):
                    pending[int(path.stem)] = row
            if pending:
                for i,(m,a,b,p,action) in enumerate(base_jobs(group,d.name)):
                    if i in pending:
                        assert action=='ranked'
                        yield group,d.name+f'-{i:02}',pending.pop(i),(m,a,*geometry(m),500+i,b,p,guard),4105
                    if not pending:
                        break
                assert not pending


def partial():
    from .check_partial_t017 import pairs
    table = {(key,mode):row for mode,key,_,row in pairs() if eligible(vote(row))}
    for name,ref,args in candidates():
        if eligible(vote(ref)):
            yield 'distort',name,ref,args,4503
        for mode in MODES:
            if (name,mode) in table:
                row = table.pop((name,mode))
                changed,stats = change(args,mode)
                assert row['mesh']==stats
                yield mode,name,row,changed,4503
    assert not table


def trial(args,ref,seed):
    guard()
    result,info = predict(*args,seed=seed)
    assert all(v==vote(ref)[k] for k,v in info['vote'].items())
    if 'n' in ref:
        assert info['n']==ref['n']
    m = args[0]
    old,new,after = [displacement(m.up,q,np.eye(4)) for q in (*args[5:7],result)]
    assert [old,new]==[ref['old'],ref['new']]
    return dict(old=old,new=new,after=after,**info)


def run():
    guard()
    OUT.mkdir(parents=True)
    count = 0
    for source in (original,partial):
        for group,name,row,args,seed in source():
            guard()
            (OUT/group).mkdir(exist_ok=True)
            write(OUT/group/(name+'.json'),trial(args,row,seed))
            count += 1
            if count%5==0:
                print('completed',count)
    meta = seal(OUT)
    assert meta['n']==count
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
