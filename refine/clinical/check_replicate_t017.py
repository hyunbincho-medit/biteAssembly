"""Independent checks of E041 panel decisions, stage seal and paired changes."""
from hashlib import sha256
import json
import numpy as np
from .test_replicate_t017 import OUT, guard


def accepted(info):
    near = info['near']
    far = info['rivals']
    assert all(0<=d<2 for d in near)
    assert all(0<=s<=1.000001 for s in far)
    assert len(near)+len(far)<=3
    assert info['safe']==(info['valid']>=50 and info['contact']>=18 and info['deep']==0)
    if far or near:
        assert info['safe'] and 0<=info['polished']<=1.000001
    margin = bool(far) and all(s<.98*info['polished'] for s in far)
    assert margin==info['margin']
    result = bool(near) and margin
    assert result==info['keep']==(info['reason']=='keep')
    return result


def count(root,n):
    guard()
    files = sorted(root.glob('*/*.json'))
    assert len(files)==n
    h = sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
    assert json.loads((root/'done.json').read_text())==dict(n=n,sha256=h)
    print(root.name,n,h)
    for d in sorted({f.parent for f in files}):
        guard()
        rows = [json.loads((d/f'{i:02}.json').read_text()) for i in range(36)]
        rows = [r for r in rows if r['action']=='ranked']
        for r in rows:
            accepted(r)
        old = np.array([r['old'] for r in rows])
        new = np.array([r['new'] for r in rows])
        def results(k):
            mask = np.array([r[k] for r in rows],bool)
            after = np.where(mask,new,old)
            return [int(x.sum()) for x in (mask, (old>5)&(after<=5), (old<=5)&(after>5),
                                            after>=old+.5, (new<old)&~mask)]
        print(d.name,*(results(k) for k in ('raw','margin','keep')))


if __name__=='__main__':
    for tag,n in [('synthetic1',216),('noise1',288),('tilt1',216)]:
        count(OUT/tag,n)
