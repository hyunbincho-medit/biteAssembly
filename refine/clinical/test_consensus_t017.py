"""E051 replay restricted to E050 vetoes, without changing any control output."""
import numpy as np
from .test_partial_t017 import guard,seal,write,displacement,candidates
from .test_paired_vote_t017 import crop
from .test_paired_veto_t017 import OUT as FIRST,MODES
from .test_crop_holdout_t017 import OUT as SECOND,generate,geometry
from .check_paired_veto_t017 import verify
from .check_crop_holdout_t017 import collect,read
from .consensus_t017 import rescue

OUT = FIRST.parent.parent/'E051'/'consensus1'


def cases():
    assert verify()
    collect()
    for root,group,factory,make in [(FIRST,'veto1',candidates,crop),(SECOND,'crop2',generate,geometry)]:
        pending = {}
        for p in sorted(root.glob('*/*.json')):
            guard()
            data = read(p)
            t = data.get('review',data)
            if not t.get('veto'):
                continue
            key,mode = (p.stem,p.parent.name) if root==FIRST else (p.parent.name,p.stem)
            assert mode in MODES
            pending[key,mode] = t
        if not pending:
            continue
        for name,ref,args in factory():
            for mode in MODES:
                if (name,mode) in pending:
                    t = pending.pop((name,mode))
                    assert t['final']==ref['old']
                    yield group,mode+'-'+name,t,make(args,mode)
            if not pending:
                break
        assert not pending


def run():
    guard()
    OUT.mkdir(parents=True)
    n = 0
    for group,key,row,args in cases():
        guard()
        (OUT/group).mkdir(exist_ok=True)
        q,info = rescue(*args,row['trials'])
        after = displacement(args[0].up,q,np.eye(4))
        write(OUT/group/(key+'.json'),dict(old=row['final'],after=after,**info))
        n += 1
    meta = seal(OUT)
    assert meta['n']==n and n>=4
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
