"""E067 synthetic storage and gate regression. No scan I/O or SSH."""
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import io
from .test_rank_noise_t017 import guard
from .test_stage_gates_t017 import synthetic_row,record,expect_blocked
from . import study_region_keep_t017 as exp


def test_stage():
    guard()
    base = exp.base
    with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        root = Path(tmp)
        pair = [root/'synthetic'/'pair']
        a,b,c,d = [root/k for k in ('a','b','c','d')]
        for p in a,b,c:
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
        exp.save(c/'screen/summary.json',base.scores(rows))
        def mock(i,*args):
            if i==500:
                return [None,None,dict(info=dict(action='regions'),result=record(6,2.),seconds=.5)]
            return [None]*3
        def stage(write=False):
            return exp.stage(d,cfg,meta,'screen',500,write)
        with patch.object(base.prev,'SOURCE',a),patch.object(base.prev,'OUT',b),patch.object(base,'OUT',c), \
             patch.object(base,'selected',return_value=[pair]*1200),patch.object(base,'table',return_value={'synthetic':None}), \
             patch.object(base,'frame',return_value=None),patch.object(base,'flags_for',return_value=[False]*1200), \
             patch.object(exp,'process',side_effect=mock):
            s = stage(True)
            assert exp.passed(s) and s==stage()
            for k in ('pen_up','lost_contact','new5','ge05','loss_up','rescued5'):
                altered = deepcopy(s)
                z = altered['L6']
                if k in ('pen_up','lost_contact'):
                    z[k] = 1
                else:
                    z['vs_anchor'][k] = int(k!='rescued5')
                assert not exp.passed(altered)
            expect_blocked(lambda:exp.stage(d,cfg,meta,'repeat',1700,True))
            path = d/'screen/0500.json'
            saved = exp.read(path)
            saved['decisions'][2]['result']['rmse'] = 1.
            exp.save(path,saved)
            expect_blocked(stage)
    print('synthetic screen, score gates, absent repeat, tamper detection OK')


if __name__=='__main__':
    test_stage()
