"""Exercise E038 storage, replay, GT isolation and conditional progression."""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from . import study_mutual_t017 as exp, check_mutual_t017 as audit
from .test_stage_gates_t017 import synthetic_row, record, expect_blocked, test_stop
from .test_mutual_t017 import cases,guard


def test_gt():
    guard()
    mesh,low,ln,a,b = next(cases(4.,Counter()))
    choices = []
    for change in (0.,2.):
        gt = np.eye(4)
        gt[1,3] += change
        data = (None,(mesh.up,low),(mesh.un,ln),(gt,np.eye(4)))
        def metric(p):
            return exp.metrics(mesh,p,exp.apply(gt,mesh.up),mesh.evaluate(gt)[1],None,np.eye(4))
        row = synthetic_row()
        row['controls'][2]['initial'] = metric(a)
        old = metric(b)
        row['trials'][2].update(anchor=old,result=old,previous=old,info=dict(action='rejected'))
        with TemporaryDirectory() as tmp, patch.object(exp,'PRIOR',Path(tmp)/'prior'), \
             patch.object(exp,'load',return_value=data), patch.object(exp,'Measure',return_value=mesh), \
             patch.object(audit,'load',return_value=data), patch.object(audit,'Measure',return_value=mesh):
            d = Path(tmp)/'screen'
            d.mkdir()
            (exp.PRIOR/'screen').mkdir(parents=True)
            i = 500+int(change/2)
            exp.save(exp.PRIOR/'screen'/f'{i:04}.json',row)
            exp.process((d,i,[],[],None))
            saved = exp.read(d/f'{i:04}.json')
            both = [saved[k][2] for k in exp.ARMS]
            for t in both:
                assert audit.check_action(row['controls'][2],row['trials'][2],t)
                assert t['info']['action']=='ranked'
            def replay():
                audit.replay(i,[],[],row['controls'][2],both)
            replay()
            choices.append(deepcopy(both))
            both[1]['info']['accepted'] += 1
            expect_blocked(replay)
    for x,y in zip(*choices):
        assert x['result']['pose']==y['result']['pose'] and x['info']==y['info']
        assert abs(x['result']['rmse']-y['result']['rmse'])>.1


def test_stage():
    guard()
    with TemporaryDirectory() as tmp, patch.object(audit,'selected',return_value=[[]]*1200), \
         patch.object(audit,'flags_for',return_value=[False]*1200), \
         patch.object(audit,'replay') as replay, redirect_stdout(io.StringIO()):
        out,prior = Path(tmp)/'out',Path(tmp)/'prior'
        for root in (out,prior):
            (root/'screen').mkdir(parents=True)
        cfg = dict(inputs=[[]]*1200)
        exp.save(out/'manifest.json',cfg)
        meta = exp.digest(out/'manifest.json')
        rows = []
        for i in range(500,1700):
            r = synthetic_row()
            if i<502:
                r['controls'][2]['initial']['stats'].update(depth_mm=.9,suspected_mm2=11.,contact_mm2=10.)
                t = r['trials'][2]
                t['result'] = t['previous'] = t['anchor'] = record(6,5.5)
                t['info'] = dict(action='rejected')
            exp.save(prior/'screen'/f'{i:04}.json',r)
            z = dict(controls=r['controls'],mutual=deepcopy(r['trials']),one_way=r['trials'])
            if i<502:
                t = z['mutual'][2]
                t.update(info=dict(action='ranked',tries=3,accepted=1),result=record(6,2. if i==500 else 5.4))
                t['result']['stats']['contact_mm2'] = 110.
                z['one_way'][2]['info'] = dict(action='rejected',tries=3,accepted=0)
            rows.append(z)
            exp.save(out/'screen'/f'{i:04}.json',z)
        def verify():
            return audit.verify_stage(out,prior,cfg,meta,'screen',500)
        def finish(ok):
            s = {arm:exp.report(exp.arm_rows(rows,arm)) for arm in exp.ARMS}
            assert exp.advance(s['mutual']) and not exp.advance(s['one_way'])
            exp.finish(out/'screen',meta,1200,s,ok)
        finish(True)
        counts = verify()
        assert replay.call_count==2 and counts[6,(True,False,True)]==1
        rows[0]['one_way'][2]['info']['tries'] = 4
        exp.save(out/'screen/0500.json',rows[0])
        expect_blocked(verify)
        rows[0]['one_way'][2]['info']['tries'] = 3
        exp.save(out/'screen/0500.json',rows[0])
        rows[1]['mutual'][2]['result']['rmse'] = 6.
        exp.save(out/'screen/0501.json',rows[1])
        finish(True)
        expect_blocked(verify)
        finish(False)
        verify()


if __name__=='__main__':
    for fn in (test_stop,test_gt,test_stage):
        fn()
        print(fn.__name__,'ok',flush=True)
