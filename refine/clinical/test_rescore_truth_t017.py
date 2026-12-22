"""Check the actual E045 replacement and evaluation separation on synthetic meshes."""
import json
from unittest.mock import patch
import numpy as np
from . import study_rescore_t017 as exp
from . import test_distort_t017 as panel
from .test_stage_gates_t017 import synthetic_row


def test_truth():
    panel.guard()
    assert panel.seal(panel.OUT)==dict(n=576,sha256='90da8d54956ef6f332082a8b2724c5d65d6e6642e9a25e151fb5b17af37a0c88')
    checked = 0
    for path in sorted(panel.OUT.glob('*/*.json')):
        panel.guard()
        row = json.loads(path.read_text())
        if row.get('action')!='replace':
            continue
        period,flip,amp = path.parent.name.split('-')
        data = panel.fixture(float(period),int(flip),float(amp))
        with patch.object(panel,'evaluate',wraps=panel.evaluate) as spy:
            assert panel.trial(data,int(path.stem))==row
            m,initial,upper,lower,i,b,p,_ = spy.call_args.args
        z = synthetic_row()
        z['controls'][2]['initial'] = dict(z['controls'][2]['initial'],pose=initial.tolist())
        t = z['trials'][2]
        t.update(info=dict(action='ranked'),previous=dict(t['previous'],pose=b.tolist()),
                 result=dict(t['result'],pose=p.tolist()))
        src = dict(controls=z['controls'],mutual=z['trials'])
        records = [None,None,dict(vote=dict(keep=True,reason='keep',n=2048))]
        # Confirm the E041 prerequisite on the actual default 4105 sample.
        v = exp.prev.decide(upper,lower,i,b,p)
        if not v['keep']:
            continue
        records[2]['vote'] = v
        observations = []
        for shift in (0.,2.):
            panel.guard()
            u = np.eye(4)
            u[0,3] = shift
            t['result']['rmse'] = 99.+shift
            fake = ([upper,lower],(m.up,None),(m.un,None),(u,np.eye(4)))
            with patch.object(exp,'load',return_value=fake),patch.object(exp,'Measure',return_value=m):
                a = exp.process(i,[],[],None,src,records)[2]
            assert a['info']['action']=='replace'
            observations.append(a)
        x,y = observations
        assert x['info']==y['info'] and x['result']['pose']==y['result']['pose']
        assert abs(x['result']['rmse']-y['result']['rmse'])>1.e-3
        checked+=1
    assert checked>0
    print('replacements with invariant choices after GT substitution',checked)


if __name__=='__main__':
    test_truth()
