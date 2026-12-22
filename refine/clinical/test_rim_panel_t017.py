"""E059. Enriched synthetic panel with a frozen upstream candidate."""
from copy import copy
from unittest.mock import patch
import numpy as np
from .test_crop_holdout_t017 import panel, first, second, Surface, CenterSurface, verify_one
from .test_rim_rescue_t017 import guard, write, seal, trial, OUT as PREV
from .check_rim_rescue_t017 import check, validate

OUT = PREV.parent.parent/'E059'/'panel1'
PERIODS = (3.1,3.2,3.45,3.6)
AMPS = (.025,.095)
INDICES = (1,2,10,11,22,23,34,35)
MODES = ('straight','wave','mirror')


def generate():
    for period in PERIODS:
        for amp in AMPS:
            data = panel.fixture(period,1,amp)
            for i in INDICES:
                guard()
                with patch.object(panel,'evaluate',return_value=(np.eye(4),{})) as capture:
                    ref = panel.trial(data,i)
                assert capture.call_count==int(ref['stage']=='ranked')
                yield f'{period}-{amp}-{i}',ref,capture.call_args.args if capture.called else None


def geometry(args,mode):
    m,initial,upper,(v,f),i,prior,pose,stop = args
    x,y,_ = v[f].mean(1).T
    side = x if mode=='straight' else (x if mode=='wave' else -x)+.8*np.sin(.55*y)
    low = v,f[side>=-8]
    local = copy(m)
    local.lower = CenterSurface(Surface(*low))
    return local,initial,upper,low,i,prior,pose,stop


def run():
    guard()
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
                local = geometry(args,mode)
                a = first(local)
                b = second(local,a)
                assert (a['old'],a['new'])==(ref['old'],ref['new'])
                verify_one(a,b)
                r = trial(local,b['trials']) if b['veto'] else None
                if r:
                    validate(b,r)
                write(d/(mode+'.json'),dict(base=a,review=b,rescue=r))
        if j%8==0:
            print('sets',j)
    assert j==64
    meta = seal(OUT)
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
