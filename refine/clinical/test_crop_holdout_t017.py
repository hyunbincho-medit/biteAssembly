"""E050 additional synthetic surfaces. Fixed E038 candidates, no patient files."""
from copy import copy
from unittest.mock import patch
import numpy as np
from .test_partial_t017 import guard,seal,write,panel
from .test_paired_vote_t017 import Surface,CenterSurface,trial as first
from .test_paired_veto_t017 import OUT as SOURCE,trial as second
from .check_paired_veto_t017 import verify_one,verify

OUT = SOURCE.parent/'crop2'
PERIODS = (3.05,3.85,4.35)
MODES = ('whole','negative','positive')


def geometry(args,mode):
    m,initial,upper,(v,f),i,prior,pose,stop = args
    x,y,_ = v[f].mean(1).T
    if mode!='whole':
        sign = 1 if mode=='positive' else -1
        f = f[sign*(x+.25*y)<=9.]
    local = copy(m)
    local.lower = CenterSurface(Surface(v,f))
    return local,initial,upper,(v,f),i,prior,pose,stop


def generate():
    for period in PERIODS:
        for flip in (0,1):
            data = panel.fixture(period,flip,.06)
            for i in range(36):
                guard()
                with patch.object(panel,'evaluate',return_value=(np.eye(4),{})) as capture:
                    ref = panel.trial(data,i)
                assert capture.call_count==int(ref['stage']=='ranked')
                args = capture.call_args.args if capture.called else None
                yield f'{period}-{flip}-{i:02}',ref,args


def run():
    guard()
    if not verify():
        raise SystemExit(76)
    OUT.mkdir()
    for j,(name,ref,args) in enumerate(generate(),1):
        guard()
        d = OUT/name
        d.mkdir()
        if args is None:
            write(d/'skipped.json',dict(stage=ref['stage']))
        else:
            for mode in MODES:
                local = geometry(args,mode)
                a = first(local)
                b = second(local,a)
                assert (a['old'],a['new'])==(ref['old'],ref['new'])
                verify_one(a,b)
                write(d/(mode+'.json'),dict(base=a,review=b))
        if j%36==0:
            print('sets',j)
    assert j==216
    meta = seal(OUT)
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
