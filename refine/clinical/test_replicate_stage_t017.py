"""E041 train replay guards, without reading scan data or opening SSH."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from . import study_replicate_t017 as exp
from .test_stage_gates_t017 import test_stop, synthetic_row, record, expect_blocked
from .test_mutual_t017 import guard, flat


def test_geometry():
    guard()
    m,_,_ = flat(4.)
    xyz,f = np.unique(m.lower.tri.reshape(-1,3),axis=0,return_inverse=True)
    f = f.reshape(-1,3)
    high,low = (xyz+[0,0,.1],f[:,::-1]),(xyz,f)
    pose,prior = np.eye(4),np.eye(4)
    prior[:3,3] = [3.,1.,1.]
    row = synthetic_row()
    t = row['trials'][2]
    t.update(info=dict(action='ranked'),result=record(6,.3),previous=record(6,5.5))
    t['previous']['pose'] = prior.tolist()
    src = dict(mutual=row['trials'],controls=row['controls'])
    votes = []
    for val in (0.,99.):
        t['result']['rmse'] = val
        with patch.object(exp,'load',return_value=([high,low],None,None,(None,None))):
            votes.append(exp.process(500,[],[],src)[2]['vote'])
    assert votes[0]==votes[1] and votes[0]['n']==2048
    assert votes[0]['safe'] and votes[0]['polished'] is not None
    far = np.eye(4)
    far[2,3] = 8
    assert exp.decide(high,low,500,far,far)['reason']=='sparse'
    assert exp.decide((high[0],f[:1]),low,500,prior,pose)['reason']=='no_surface'
    print('geometry',votes[0]['reason'],flush=True)


def test_stage():
    guard()
    with TemporaryDirectory() as tmp, patch.object(exp,'selected',return_value=[[]]*1200), \
         patch.object(exp,'flags_for',return_value=[False]*1200), \
         patch.object(exp,'SOURCE',Path(tmp)/'source'), redirect_stdout(io.StringIO()):
        out = Path(tmp)/'out'
        for root in (exp.SOURCE,out):
            (root/'screen').mkdir(parents=True)
        cfg = dict(tags=['screen'],inputs=[[]]*1200)
        exp.save(out/'manifest.json',cfg)
        meta = exp.digest(out/'manifest.json')
        v = dict(near=[.3],rivals=[.4],keep=True,margin=True,reason='keep',
                 valid=100,contact=60,deep=0,polished=.9,n=150,safe=True)
        rows,controls = [],[]
        for i in range(500,1700):
            guard()
            z = synthetic_row()
            src = dict(controls=z['controls'],mutual=z['trials'])
            r = [None]*3
            if i==500:
                z['trials'][2].update(info=dict(action='ranked'),result=record(6,2.))
                r[2] = dict(vote=v,seconds=.01)
            name = f'{i:04}.json'
            path = exp.SOURCE/'screen'/name
            exp.save(path,src)
            exp.save(out/'screen'/name,dict(records=r,source=exp.digest(path)))
            rows.append(exp.assemble(src,r))
            controls.append(z)
        exp.save(exp.SOURCE/'screen/summary.json',dict(mutual=exp.report(controls)))
        assert exp.active_screen()
        s = exp.scores(rows)
        assert exp.passed(s)
        exp.finish(out/'screen',meta,1200,s,True)
        def verify():
            exp.audit(out,cfg,meta,'screen',500)
        with patch.object(exp,'load',return_value=([None,None],)),patch.object(exp,'decide',return_value=v):
            verify()
            path = out/'screen/0500.json'
            r = exp.read(path)
            r['records'][2]['vote']['near'] = []
            exp.save(path,r)
            expect_blocked(verify)
        for key in ('pen_up','ge05','new5','rescued5'):
            other = deepcopy(s)
            q = other['keep']['L6']
            if key=='pen_up':
                q[key] = 1
            else:
                q['vs_anchor'][key] = int(key!='rescued5')
            assert not exp.passed(other)
        for t in rows:
            t['keep'][2]['result'] = t['keep'][2]['previous']
        assert not exp.passed(exp.scores(rows))


if __name__=='__main__':
    for fn in (test_stop,test_geometry,test_stage):
        fn()
        print(fn.__name__,'ok',flush=True)
