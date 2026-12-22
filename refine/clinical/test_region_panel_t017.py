"""E065. New severe starts around the E061 single-phase failure."""
from copy import copy
from unittest.mock import patch
import numpy as np
from .test_crop_holdout_t017 import panel,first,second,Surface,CenterSurface,verify_one
from .test_spatial_rim_t017 import OUT as PREV,trial,guard,read,write,seal
from .check_spatial_rim_t017 import check,validate

OUT = PREV.parent.parent/'E065'/'panel1'
PERIODS = (3.,3.125,3.14,3.16,3.175,3.3)
AMPS = (.105,.13,.15)
INDICES = (33,34)
MODES = ('flat','wave')


def generate():
    for per in PERIODS:
        for amp in AMPS:
            data = panel.fixture(per,1,amp)
            for i in INDICES:
                guard()
                with patch.object(panel,'evaluate',return_value=(np.eye(4),{})) as cap:
                    ref = panel.trial(data,i)
                assert cap.call_count==int(ref['stage']=='ranked')
                yield f'{per}-{amp}-{i}',ref,cap.call_args.args if cap.called else None


def observed(args,mode):
    m,initial,upper,(v,f),i,prior,pose,stop = args
    x,y,_ = v[f].mean(1).T
    keep = x>=-8 if mode=='flat' else (x+.45*np.sin(.55*y)>=-8.5)
    lower = v,f[keep]
    local = copy(m)
    local.lower = CenterSurface(Surface(*lower))
    return local,initial,upper,lower,i,prior,pose,stop


def run():
    guard()
    assert seal(PREV)['sha256']=='8444a2ab2d90d3143b7a082b3215cacdfda04e11f219658c854cc294657f5dfb'
    assert check()
    OUT.mkdir(parents=True)
    for j,(name,ref,args) in enumerate(generate(),1):
        guard()
        d = OUT/name
        d.mkdir()
        if args is None:
            write(d/'skip.json',dict(stage=ref['stage']))
        else:
            for mode in MODES:
                guard()
                local = observed(args,mode)
                a = first(local)
                b = second(local,a)
                verify_one(a,b)
                assert (a['old'],a['new'])==(ref['old'],ref['new'])
                single = b['veto'] and sum(t['veto'] for t in b['trials'])==1
                r = trial(local,b) if single else None
                if r:
                    validate(b,r)
                write(d/(mode+'.json'),dict(base=a,review=b,decision=r))
        if j%6==0:
            print('sets',j)
    assert j==36
    meta = seal(OUT)
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
