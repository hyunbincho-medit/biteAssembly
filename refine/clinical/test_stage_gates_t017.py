"""Synthetic stage checks for E034/E035. No data loader calls or worker dispatch."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from . import study_incumbent_t017 as speed
from . import study_interleave_t017 as search
from . import study_release, check_interleave_t017 as verify
from .check_replica_t017 import compare


def expect_blocked(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('unexpected approval')


def test_stop():
    with TemporaryDirectory() as root, patch.object(study_release,'ROOT',Path(root)):
        with patch.object(study_release.time,'time',return_value=study_release.LIMIT-1):
            assert not study_release.stop()
            (Path(root)/'STOP').touch()
            assert study_release.stop()
            try:
                search.require_resources()
            except SystemExit as e:
                assert e.code==75
            else:
                raise AssertionError('STOP ignored')
    with TemporaryDirectory() as root, patch.object(study_release,'ROOT',Path(root)):
        with patch.object(study_release.time,'time',return_value=study_release.LIMIT):
            assert study_release.stop()


def test_speed():
    for change,match in [(-.3,True),(.3,True),(-.3,False)]:
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            p = d/'pilot'
            p.mkdir()
            rows = []
            speed.save(d/'manifest.json',{'synthetic':True})
            meta = speed.digest(d/'manifest.json')
            for i in range(1700,1740):
                trials = {}
                for j,k in enumerate(('L4','L6'),1):
                    a = 1+i/2000
                    equal = match or i!=1700 or j==2
                    trials[k] = dict(original=a,optimized=a+change,route='keep',hits=2,misses=1,
                                     equal=equal,archived=True,reverse=bool((i+j)%2),
                                     max_abs=0 if equal else .01)
                row = dict(build=.25,trials=trials,passed=all(v['equal'] for v in trials.values()))
                speed.save(p/f'{i:04}.json',row)
                rows.append(row)
            s = speed.summarize(rows)
            ok = match and change<0
            speed.finish(p,meta,40,s,ok)
            with redirect_stdout(io.StringIO()):
                assert speed.audit(d,meta,'pilot')==ok
                expect_blocked(lambda: speed.audit(d,'0'*64,'pilot'))
                with (p/'summary.json').open('a') as f:
                    f.write(' ')
                expect_blocked(lambda: speed.audit(d,meta,'pilot'))


def record(level, value):
    stats = dict(contact_mm2=30.,suspected_mm2=0.,depth_mm=0.,valid=200,unknown=0.)
    return dict(level=level,rmse=value,pose=np.eye(4).tolist(),stats=stats,lost=2,
                directional_rms=None,precision=.6,recall=.6)


def synthetic_row():
    controls,trials = [],[]
    for k,v in ((0,0.),(4,.9),(6,5.5)):
        a = record(k,v)
        controls.append(dict(level=k,initial=a,baseline=a))
        trials.append(dict(level=k,result=a,anchor=a,previous=a,retain=a,
                           info=dict(action='unchanged'),seconds=.001))
    return dict(controls=controls,trials=trials)


def test_search_gate():
    rows = [synthetic_row() for _ in range(8)]
    assert not search.advance(search.report(rows))
    rows[1]['trials'][2].update(result=record(6,4.),info=dict(action='interleave'))
    s = search.report(rows)
    compare(rows,s)
    assert search.advance(s)
    for k,value in ((0,.5),(1,.91),(2,6.)):
        bad = deepcopy(rows)
        bad[0]['trials'][k]['result'] = record((0,4,6)[k],value)
        if k==2:
            bad[0]['trials'][2]['previous'] = record(6,5.)
        assert not search.advance(search.report(bad))
    rows[1]['trials'][2]['result']['lost'] = 3
    assert not search.advance(search.report(rows))


def test_stage():
    # Materialize only synthetic records. Replace the split and quality lookups.
    with TemporaryDirectory() as tmp:
        out, prior = Path(tmp)/'out',Path(tmp)/'prior'
        for folder in (out,prior):
            (folder/'screen').mkdir(parents=True)
        cfg = dict(synthetic=True)
        search.save(out/'manifest.json',cfg)
        meta = search.digest(out/'manifest.json')
        r = synthetic_row()
        for i in range(500,1700):
            for root in (out,prior):
                search.save(root/'screen'/f'{i:04}.json',r)
        s = search.report([r]*1200)
        assert not search.advance(s)
        search.finish(out/'screen',meta,1200,s,False)
        def audit():
            verify.verify_stage(out,prior,cfg,meta,'screen',500)
        with patch.object(verify,'selected',return_value=[]), \
             patch.object(verify,'flags_for',return_value=[False]*1200), redirect_stdout(io.StringIO()):
            audit()
            r['trials'][2]['info']['action']='interleave'
            search.save(out/'screen'/'0500.json',r)
            expect_blocked(audit)


if __name__=='__main__':
    for check in (test_stop,test_speed,test_search_gate,test_stage):
        check()
        print(check.__name__, 'ok')
