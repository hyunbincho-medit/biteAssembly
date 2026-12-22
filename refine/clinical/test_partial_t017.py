"""E046 fixed-candidate sensitivity of E041/E045. Synthetic surfaces only."""
import json
from unittest.mock import patch
import numpy as np
from . import test_distort_t017 as panel
from .test_distort_t017 import guard, seal, displacement
from .surface import topology
from .check_distort_t017 import errors

SOURCE = panel.OUT
ROOT = SOURCE.parent.parent/'E046'/'partial1'
REFERENCE = dict(n=576,sha256='90da8d54956ef6f332082a8b2724c5d65d6e6642e9a25e151fb5b17af37a0c88')
MODES = ('left','right','reverse','target')
write = panel.panels.write


def candidates():
    guard()
    assert seal(SOURCE)==REFERENCE==json.loads((SOURCE/'done.json').read_text())
    for d in sorted(p for p in SOURCE.iterdir() if p.is_dir()):
        period,flip,amp = d.name.split('-')
        data = panel.fixture(float(period),int(flip),float(amp))
        for path in sorted(d.glob('*.json')):
            guard()
            ref = json.loads(path.read_text())
            if ref['stage']!='ranked':
                continue
            errors(ref)
            with patch.object(panel,'evaluate',return_value=(np.eye(4),{})) as capture:
                replay = panel.trial(data,int(path.stem))
                assert replay['after']==0 and replay['old']==ref['old'] and replay['new']==ref['new']
                assert capture.call_count==1
            yield d.name+'-'+path.stem,ref,capture.call_args.args


def change(args,mode):
    mesh,initial,upper,lower,i,prior,pose,stop = args
    v,f = lower if mode=='target' else upper
    x = v[f].mean(1)[:,0]
    if mode=='reverse':
        g = f.copy()
        g[abs(x)<3.5] = g[abs(x)<3.5,::-1]
    elif mode in ('left','right','target'):
        g = f[x>=-7] if mode=='left' else f[x<=7]
    else:
        raise ValueError(mode)
    _,_,good,_ = topology(v,g)
    assert 0<good.sum()<len(g)
    if mode=='target':
        lower = v,g
    else:
        upper = v,g
    return (mesh,initial,upper,lower,i,prior,pose,stop),dict(
        faces=len(g),valid_faces=int(good.sum()),original=len(f))


def trial(args,ref):
    guard()
    result,info = panel.evaluate(*args)
    row = dict(stage='ranked',old=ref['old'],new=ref['new'],
               after=displacement(args[0].up,result,np.eye(4)),**info)
    errors(row)
    return row


def run():
    guard()
    ROOT.mkdir(parents=True)
    for j,(name,ref,args) in enumerate(candidates(),1):
        guard()
        d = ROOT/name
        d.mkdir()
        for mode in MODES:
            variant,stats = change(args,mode)
            row = trial(variant,ref)
            write(d/(mode+'.json'),dict(**row,mesh=stats))
        if j%5==0:
            print('sets',j)
    meta = seal(ROOT)
    assert meta['n']==31*len(MODES)
    write(ROOT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
