"""Test the E074 paired denominator and comparison arms on synthetic records."""
from unittest.mock import patch
import numpy as np
from . import study_reverse_t017 as exp
from .test_rank_noise_t017 import guard
from .test_stage_gates_t017 import expect_blocked


def test_pairs():
    guard()
    def record(shift):
        q = np.eye(4)
        q[0,3] = shift
        return dict(pose=q.tolist())
    def decision(action,shift):
        return dict(info=dict(action=action),result=record(shift))
    rows = dict(keep=[dict(decision('keep',2.),previous=record(3.)) for _ in range(3)])
    selected = [decision(k,1.) for k in ('keep','consensus','regions')]
    calls = []
    def screen(u,l,q,stop):
        stop()
        calls.append(q[0,3])
        return dict(valid=10,oblique=0,deep=0,depth=0.)
    with patch.object(exp.base,'load',return_value=([None,None],)) as loader, \
         patch.object(exp,'screen',side_effect=screen):
        expect_blocked(lambda:exp.process(500,[],['invalid'],rows,selected))
        assert not loader.called
        assert exp.process(500,[],[],rows,[decision('rollback',0.)]*3)=={}
        assert not loader.called
        z = exp.process(500,[],[],rows,selected)
        assert loader.call_count==1 and calls==[1.,2.,3.]*2 and list(z)==['L4','L6']
    z['L4']['candidate'].update(deep=1,depth=.6)
    z['L4']['prior'].update(oblique=1)
    z['L6']['old'].update(deep=2,depth=.8)
    z['L6']['candidate'].update(oblique=2)
    report = exp.summarize([{},z],[False,True])
    assert report['all']['changed']==1 and report['all']['sets']==2
    assert report['gap_gt05']['L4']['old']['new']==1
    assert report['all']['L4']['prior']['paired']==0
    assert report['all']['L6']['candidate']['oblique']==1
    assert report['all']['L6']['old']['paired']==0 and report['all']['L6']['old']['cleared']==0
    z['L6']['candidate']['oblique'] = 0
    assert exp.summarize([z],[True])['all']['L6']['old']['cleared']==1
    print('source hashes, bypasses, paired poses, oblique and unknown handling OK')


if __name__=='__main__':
    test_pairs()
