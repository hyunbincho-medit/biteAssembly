"""E074 synthetic storage and gate regression. No scan I/O or SSH."""
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import io
from .test_rank_noise_t017 import guard
from .test_stage_gates_t017 import synthetic_row,record,expect_blocked
from . import study_reverse_t017 as exp


def test_stage():
    guard()
    base = exp.base
    with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        root = Path(tmp)
        pair = [root/'synthetic'/'pair']
        a,b,c,e,d = [root/k for k in ('a','b','c','e','d')]
        for p in a,b,c,e:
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
        summary = {k:dict(actions={}) for k in exp.LEVELS}
        summary['L6']['actions']['regions'] = 1
        exp.save(e/'screen/summary.json',summary)
        def stage(write=False):
            return exp.stage(d,cfg,meta,'screen',500,write)
        normal = dict(oblique=0,valid=50,deep=0,depth=0.)
        bad = dict(oblique=0,valid=50,deep=1,depth=.67)
        absent = dict(oblique=0,valid=0,deep=0,depth=0.)
        with patch.object(base.prev,'SOURCE',a),patch.object(base.prev,'OUT',b),patch.object(base,'OUT',c), \
             patch.object(exp.prev,'OUT',e),patch.object(base,'selected',return_value=[pair]*1200), \
             patch.object(base,'flags_for',return_value=[True]+[False]*1199), \
             patch.object(exp,'digest',side_effect=lambda p: 'synthetic' if p==pair[0] else base.digest(p)), \
             patch.object(base,'load',return_value=([None,None],)) as loader, \
             patch.object(exp,'screen',side_effect=[bad,normal,absent]*3):
            assert exp.active()
            cfg['inputs'] = [['synthetic']]*1200
            exp.save(d/'manifest.json',cfg)
            meta = exp.digest(d/'manifest.json')
            r = stage(True)
            assert r==stage() and loader.call_count==2
            assert r['gap_gt05']['changed']==1 and not r['gap_le05']['changed']
            z = r['all']['L6']
            assert z['old']['new']==1 and z['prior']['unknown']==1 and z['prior']['paired']==0
            expect_blocked(lambda:exp.stage(d,cfg,meta,'repeat',1700,True))
            path = d/'screen/0500.json'
            entry = exp.read(path)
            entry['report']['L6']['old']['valid'] = 0
            exp.save(path,entry)
            expect_blocked(stage)
    print('E074 mock 1200 rows, bypass, unobservable pairs and tamper detection OK')


if __name__=='__main__':
    test_stage()
