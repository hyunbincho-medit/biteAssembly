"""E058 locked E050 reevaluation. Only change previously rejected decisions."""
import numpy as np
from .test_consensus_t017 import cases, guard, read, seal, write, displacement, OUT as SOURCE
from .test_dual_rim_t017 import OUT as BASE, FRESH
from .check_dual_rim_t017 import check
from .rim_rescue_t017 import rescue

OUT = SOURCE.parent.parent/'E058'/'replay1'


def trial(args,trials):
    m,_,_,_,_,prior,_,_ = args
    q,info = rescue(*args,trials)
    if info['reason']!='accepted':
        assert np.array_equal(q,prior)
    # All decisions frozen before evaluating against the synthetic identity.
    old,after = (displacement(m.up,p,np.eye(4)) for p in (prior,q))
    before,result = (m.evaluate(p)[0] for p in (prior,q))
    return dict(old=old,after=after,info=info,before=before,result=result)


def run():
    guard()
    assert seal(BASE)['sha256']=='f55061dc3895ad05f3c7b9d623959cc91d8d11051c3c5722a6780137bbcad2a8'
    assert seal(FRESH)['sha256']=='8c2f1fcc2b7ac063d4ded1bc2c43aa4c941e49903a66f833c3e8a2eb122fc255'
    assert seal(SOURCE)['sha256']=='c8ee76dd05f8f614e1505512eba626555c05011ccaa95615ad2979c6ca8c9548'
    assert check()
    OUT.mkdir(parents=True)
    for group,key,row,args in cases():
        guard()
        data = trial(args,row['trials'])
        ref = read(SOURCE/group/(key+'.json'))
        assert data['old']==ref['after']==row['final']
        assert all(ref[k]==v for k,v in data['info'].items() if k not in ('reason','loss','unresolved'))
        (OUT/group).mkdir(exist_ok=True)
        write(OUT/group/(key+'.json'),data)
    meta = seal(OUT)
    assert meta['n']==4
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
