"""E053 matched mechanisms. E051 alternatives are fixed before any masking."""
from copy import copy
from unittest.mock import patch
import numpy as np
from . import consensus_t017 as consensus
from .test_boundary_loss_t017 import OUT as SOURCE, cases, guard, read, seal, write, Surface, CenterSurface
from .open_edge_t017 import explain, perimeter

OUT = SOURCE.parent.parent/'E053'/'edge1'
MODES = ('cut','flip','mixed','hole','oblique','whole')


def proposals():
    assert seal(SOURCE)==read(SOURCE/'done.json')==dict(n=3,sha256='02a5014f3433a2cbf544fc192c7ebb86f286cb1d7a45b1aa56fca3ca6322da26')
    for group,key,row,args in cases():
        guard()
        p = SOURCE/group/(key+'.json')
        if not p.exists():
            continue
        poses = []
        original = consensus.refine
        def capture(*a):
            pose = original(*a)
            poses.append(pose)
            return pose
        with patch.object(consensus,'refine',capture):
            _,info = consensus.rescue(*args,row['trials'])
        assert info['reason']=='geometry' and len(poses)>=2
        yield key,args,poses[0],read(p)


def observed(args,mode):
    mesh,initial,upper,(v,cut),i,prior,pose,stop = args
    # Synthetic generator only. Classifier receives referenced faces only.
    w = len(np.unique(v[:,0]))
    grid = np.arange(len(v)).reshape(w,-1).T
    a,b,c,d = [z.ravel() for z in (grid[:-1,:-1],grid[:-1,1:],grid[1:,1:],grid[1:,:-1])]
    f = np.vstack((np.stack([a,b,c],1),np.stack([a,c,d],1)))
    x,y,_ = v[f].mean(1).T
    assert np.array_equal(f[x>=-8],cut)
    if mode in ('cut','mixed'):
        f = cut.copy()
    elif mode=='hole':
        f = f[(abs(x)>2)|(abs(y)>3)]
    elif mode=='oblique':
        f = f[x+.25*y>=-8]
    elif mode not in ('whole','flip'):
        raise ValueError(mode)
    if mode in ('mixed','flip'):
        bad = abs(v[f].mean(1)[:,0])<2
        f[bad] = f[bad,::-1]
    ids,idx = np.unique(f.ravel(),return_inverse=True)
    surface = (v[ids],idx.reshape(-1,3))
    local = copy(mesh)
    local.lower = CenterSurface(Surface(*surface))
    return (local,initial,upper,surface,i,prior,pose,stop)


def describe(args,alt):
    m,_,_,lower,_,prior,_,stop = args
    _,_,old = m.evaluate(prior)
    _,contact,new = m.evaluate(alt)
    lost = old&~new
    predicted,reason = explain(m,lower,alt,lost,stop)
    assert not (predicted&~lost).any()
    return dict(reason=reason,prior=int(old.sum()),valid=int(new.sum()),contact=int(contact.sum()),
                loss=int(lost.sum()),gain=int((new&~old).sum()),explained=int(predicted.sum()))


def run():
    guard()
    OUT.mkdir(parents=True)
    for key,args,alt,ref in proposals():
        d = OUT/key
        d.mkdir()
        for mode in MODES:
            guard()
            row = describe(observed(args,mode),alt)
            if mode=='cut':
                assert row['loss']==ref['loss'] and row['valid']==ref['alt']
            write(d/(mode+'.json'),row)
    result = seal(OUT)
    assert result['n']==3*len(MODES)
    write(OUT/'done.json',result)
    print(result)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
