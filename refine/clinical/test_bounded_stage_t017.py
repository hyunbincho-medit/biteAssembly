"""E079 synthetic storage and gate regression. No scan I/O or SSH."""
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import io
from .test_rank_noise_t017 import guard
from .test_stage_gates_t017 import synthetic_row,record,expect_blocked
from . import study_bounded_t017 as exp


def test_stage():
    guard()
    base = exp.base
    with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        root = Path(tmp)
        pair = [root/'synthetic'/'pair']
        a,b,c,e,f,d = [root/k for k in ('a','b','c','e','f','d')]
        for p in a,b,c,e,f:
            (p/'screen').mkdir(parents=True)
        d.mkdir()
        cfg = dict(tags=['screen'],inputs=[[]]*1200)
        exp.save(d/'manifest.json',cfg)
        meta = exp.digest(d/'manifest.json')
        rows = []
        for i in range(500,1700):
            guard()
            r = synthetic_row()
            src = dict(controls=r['controls'],mutual=r['trials'])
            records,decisions = [None]*3,[None]*3
            if i==500:
                src['mutual'][2].update(info=dict(action='ranked'),result=record(6,6.))
                records[2] = dict(vote=dict(margin=True,keep=True,reason='keep'),seconds=.01)
                decisions[2] = dict(info=dict(action='keep'),result=record(6,6.),seconds=.1)
            name = f'{i:04}.json'
            exp.save(a/'screen'/name,src)
            exp.save(b/'screen'/name,dict(source=exp.digest(a/'screen'/name),records=records))
            exp.save(c/'screen'/name,dict(source=exp.digest(b/'screen'/name),decisions=decisions))
            rows.append(base.assemble(src,records,decisions))
            applied = [None]*3
            if i==500:
                applied[2] = dict(info=dict(action='regions'),result=record(6,2.),seconds=.1)
            exp.save(e/'screen'/name,dict(source=exp.digest(c/'screen'/name),decisions=applied))
            signal = dict(valid=50,deep=1,depth=.71,oblique=0)
            report = dict(L6=dict(candidate=signal)) if i==500 else {}
            exp.save(f/'screen'/name,dict(source=exp.digest(e/'screen'/name),report=report))
        exp.save(f/'manifest.json',dict(tags=['screen']))
        summary = {k:dict(n=int(k=='L6'),candidate=dict(flagged=int(k=='L6'))) for k in exp.LEVELS}
        exp.save(f/'screen/summary.json',dict(all=summary))
        def stage(write=False):
            return exp.stage(d,cfg,meta,'screen',500,write)
        import numpy as np
        q = np.eye(4)
        p = q.copy()
        p[2,3] = .2
        class Mesh:
            def evaluate(self,gt):
                return {},np.ones(3,bool),None
        clean = dict(valid=60,deep=0,depth=0.,oblique=0)
        with patch.object(base.prev,'SOURCE',a),patch.object(base.prev,'OUT',b),patch.object(base,'OUT',c), \
             patch.object(exp.prev.prev,'OUT',e),patch.object(exp.prev,'OUT',f), \
             patch.object(base,'selected',return_value=[pair]*1200), \
             patch.object(base,'flags_for',return_value=[True]+[False]*1199), \
             patch.object(exp,'digest',side_effect=lambda p: 'synthetic' if p==pair[0] else base.digest(p)), \
             patch.object(base,'load',return_value=((None,None),[np.zeros((3,3))],None,(q,q))) as loader, \
             patch.object(base,'Measure',return_value=Mesh()),patch.object(exp,'screen',side_effect=[signal,clean]*3), \
             patch.object(exp,'assess',return_value=({'selected':p},'twist')), \
             patch.object(base,'metrics',side_effect=[record(6,2.),record(6,2.2)]*3):
            assert exp.active()
            cfg['inputs'] = [['synthetic']]*1200
            exp.save(d/'manifest.json',cfg)
            meta = exp.digest(d/'manifest.json')
            r = stage(True)
            assert r==stage() and loader.call_count==2
            assert r['gap_gt05']['L6']['proposed']['worse']==1
            assert r['gap_le05']['L6']['proposed']['n']==0
            assert r['all']['L0']['full']['n']==1200
            assert r['all']['L6']['proposed']['after']['mean']==2.2
            expect_blocked(lambda:exp.stage(d,cfg,meta,'repeat',1700,True))
            path = d/'screen/0500.json'
            entry = exp.read(path)
            entry['report']['L6']['after']['lost'] = 10
            exp.save(path,entry)
            expect_blocked(stage)
            exp.save(f/'screen/0500.json',dict(report=dict(L6=dict(candidate=clean))))
            assert not exp.active()
    print('E079 mock 1200 rows, single-only, paired quality, zero and tamper OK')


if __name__=='__main__':
    test_stage()
