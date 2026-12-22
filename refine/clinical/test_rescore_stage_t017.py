"""Mocked E045 train stage, no scans, SSH, or dispatch."""
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import io
import numpy as np
from .test_stage_gates_t017 import test_stop, synthetic_row, record, expect_blocked
from .test_rank_noise_t017 import guard
from . import study_rescore_t017 as exp


def test_stage():
    guard()
    with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        root = Path(tmp)
        pair = [root/'synthetic'/'pair']
        old,prior,out = [root/t for t in ('old','prior','out')]
        for d in old,prior:
            (d/'screen').mkdir(parents=True)
        out.mkdir()
        cfg = dict(tags=['screen'],inputs=[[]]*1200)
        exp.save(out/'manifest.json',cfg)
        meta = exp.digest(out/'manifest.json')
        rows = []
        for i in range(500,1700):
            guard()
            z = synthetic_row()
            src = dict(controls=z['controls'],mutual=z['trials'])
            r = [None]*3
            if i==500:
                z['trials'][2].update(info=dict(action='ranked'),result=record(6,4.))
                r[2] = dict(vote=dict(margin=True,keep=True,reason='keep',n=1024),seconds=.01)
            name = f'{i:04}.json'
            exp.save(old/'screen'/name,src)
            exp.save(prior/'screen'/name,dict(source=exp.digest(old/'screen'/name),records=r))
            rows.append(z)
        exp.save(prior/'screen/summary.json',dict(keep=exp.report(rows)))
        def mock_process(i,*args):
            if i==500:
                return [None,None,dict(info=dict(action='replace'),result=record(6,2.),seconds=.1)]
            return [None]*3
        def run(write=False):
            return exp.stage(out,cfg,meta,'screen',500,write)
        with patch.object(exp.prev,'OUT',prior),patch.object(exp.prev,'SOURCE',old), \
             patch.object(exp,'selected',return_value=[pair]*1200),patch.object(exp,'table',return_value={'synthetic':None}), \
             patch.object(exp,'frame',return_value=None),patch.object(exp,'process',side_effect=mock_process), \
             patch.object(exp,'flags_for',return_value=[False]*1200):
            assert exp.active()
            s = run(True)
            assert s==run() and exp.passed(s)
            for key in ('ge05','new5','rescue_lost','pen_up','mean'):
                q = deepcopy(s)
                level = q['keep']['L6']
                if key in ('pen_up','rescue_lost'):
                    level[key] = 1
                elif key=='mean':
                    level['vs_base']['after']['mean'] = level['vs_base']['before']['mean']
                else:
                    level['vs_base'][key] = 1
                assert not exp.passed(q)
            path = out/'screen/0500.json'
            r = exp.read(path)
            r['decisions'][2]['result']['rmse'] = 1.
            exp.save(path,r)
            expect_blocked(run)
            expect_blocked(lambda:exp.stage(out,cfg,meta,'repeat',1700,True))


if __name__=='__main__':
    test_stop()
    test_stage()
    print('1200 synthetic stage checks passed')
