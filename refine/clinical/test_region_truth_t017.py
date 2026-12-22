"""E067. Verify evaluation separation on one synthetic E065 single winner."""
import numpy as np
from unittest.mock import patch
from . import study_region_keep_t017 as exp
from .test_region_keep_t017 import OUT,PANEL,guard,seal,read,generate,MODES,observed


def test_truth():
    guard()
    assert seal(OUT)['sha256']=='a5f87bdf7cd1a7692d91f8eb6109dc15595f0848dbe614f0168892284b93e22d'
    for name,_,args in generate():
        guard()
        if args is None or not read(PANEL/name/'flat.json')['decision']:
            continue
        m,initial,upper,lower,i,b,p,_ = observed(args,MODES[0])
        frozen = []
        for shift in (0.,2.):
            guard()
            u = np.eye(4)
            u[0,3] = shift
            data = ([upper,lower],(m.up,None),(m.un,None),(u,np.eye(4)))
            r = dict(info=dict(action='keep'),previous=dict(pose=b.tolist()),
                     result=dict(pose=p.tolist(),rmse=50.+shift))
            row = dict(controls=[dict(initial=dict(pose=initial.tolist()))]*3,
                       keep=[dict(info=dict(action='rollback')),dict(info=dict(action='replace')),r])
            with patch.object(exp.base,'load',return_value=data),patch.object(exp.base,'Measure',return_value=m):
                decisions = exp.process(i,[],[],None,row)
            assert decisions[:2]==[None,None]
            frozen.append(decisions[2])
        a,b = frozen
        assert a['info']==b['info'] and a['info']['action']=='regions'
        assert a['result']['pose']==b['result']['pose']
        assert abs(a['result']['rmse']-b['result']['rmse'])>1.
        print('GT substitution changed evaluation only, two bypasses preserved')
        return
    raise AssertionError('no single winner')


if __name__=='__main__':
    test_truth()
