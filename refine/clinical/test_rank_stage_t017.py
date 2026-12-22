"""Synthetic E036 checks, including GT replacement and saved-record corruption."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from . import study_normal_rank_t017 as exp, check_normal_rank_t017 as audit
from .test_stage_gates_t017 import synthetic_row, record, expect_blocked, test_stop
from .test_ridges_t017 import ridges, original


def test_gt_replacement():
    m,low,ln = ridges(4.,True)
    m.area = 140.
    for angle in np.arange(12)*np.pi/6:
        a,b = np.eye(4),np.eye(4)
        b[:3,3] = [5*np.cos(angle),5*np.sin(angle),1.45]
        a[:3,3] = [*b[:2,3],-1.65]
        if (exp.eligible(m.evaluate(a)[0],m.evaluate(b)[0])
                and np.array_equal(original(m,low,ln,a,b)[0],b)
                and exp.propose(m,low,ln,a,b,lambda:None)[1]['action']=='ranked'):
            break
    else:
        raise AssertionError('no synthetic accepted control')
    results = []
    for change in (0.,2.):
        gt = np.eye(4)
        gt[1,3] += change
        data = (None,(m.up,low),(m.un,ln),(gt,np.eye(4)))
        def metric(p):
            return exp.metrics(m,p,exp.apply(gt,m.up),m.evaluate(gt)[1],None,np.eye(4))
        row = synthetic_row()
        row['controls'][2]['initial'] = metric(a)
        row['trials'][2].update(anchor=metric(b),result=metric(b))
        with TemporaryDirectory() as tmp, patch.object(exp,'PRIOR',Path(tmp)/'prior'), \
             patch.object(exp,'load',return_value=data), patch.object(exp,'Measure',return_value=m):
            d = Path(tmp)/'screen'
            d.mkdir()
            (exp.PRIOR/'screen').mkdir(parents=True)
            exp.save(exp.PRIOR/'screen/0500.json',row)
            exp.process((d,500,[],[],None))
            result = exp.read(d/'0500.json')['trials'][2]
            assert audit.check_action(row['controls'][2],row['trials'][2],result)=='ranked'
            results.append(result)
    x,y = results
    assert x['result']['pose']==y['result']['pose'] and x['info']==y['info']
    assert abs(x['result']['rmse']-y['result']['rmse'])>.1


def test_stage():
    with TemporaryDirectory() as tmp, patch.object(audit,'selected',return_value=[[]]*1200), \
         patch.object(audit,'flags_for',return_value=[False]*1200), \
         patch.object(audit,'geometry') as geometry, redirect_stdout(io.StringIO()):
        out,prior = Path(tmp)/'out',Path(tmp)/'prior'
        for root in (out,prior):
            (root/'screen').mkdir(parents=True)
        cfg = dict(inputs=[[]]*1200)
        exp.save(out/'manifest.json',cfg)
        meta = exp.digest(out/'manifest.json')
        rows = [synthetic_row() for _ in range(1200)]
        for r in rows[:2]:
            r['controls'][2]['initial']['stats'].update(depth_mm=2.,suspected_mm2=11.)
            # Decouple aliases introduced by synthetic_row.
            t = r['trials'][2]
            t['result'] = t['previous'] = t['anchor'] = record(6,5.5)
        for i,r in enumerate(rows,500):
            exp.save(prior/'screen'/f'{i:04}.json',r)
        for r,v in zip(rows[:2],[2.,5.4]):
            t = r['trials'][2]
            t.update(info=dict(action='ranked',tries=3,accepted=1),result=record(6,v))
            t['result']['stats']['contact_mm2'] = 110.
        for i,r in enumerate(rows,500):
            exp.save(out/'screen'/f'{i:04}.json',r)
        def verify():
            return audit.verify_stage(out,prior,cfg,meta,'screen',500)
        s = exp.report(rows)
        assert exp.advance(s)
        exp.finish(out/'screen',meta,1200,s,True)
        saved = verify()
        assert geometry.call_count==2
        assert audit.overlap(saved,saved)['rescue',True,True]==1
        other = deepcopy(saved[:2])
        other[0]['trials'][2]['result']['rmse'] = 5.6
        assert audit.overlap(other,saved[:2])['rescue',False,True]==1
        rows[1]['trials'][2]['info']['tries'] = 4
        exp.save(out/'screen/0501.json',rows[1])
        expect_blocked(verify)
        rows[1]['trials'][2]['info']['tries'] = 3
        rows[1]['trials'][2]['result']['rmse'] = 6.5
        exp.save(out/'screen/0501.json',rows[1])
        s = exp.report(rows)
        assert exp.advance(s) and s['L6']['vs_anchor']['ge1']==1
        exp.finish(out/'screen',meta,1200,s,True)
        expect_blocked(verify)
        exp.finish(out/'screen',meta,1200,s,False)
        verify()


if __name__=='__main__':
    for test in (test_stop,test_gt_replacement,test_stage):
        test()
        print(test.__name__,'ok')
