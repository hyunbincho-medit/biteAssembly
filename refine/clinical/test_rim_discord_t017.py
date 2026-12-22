"""E094. Distinguish confirmed boundary alarms from possible ones on E085 poses."""
from collections import Counter
import numpy as np
from .test_rim_holdout_t017 import OUT as PREV,panel,ROOT,guard,seal,write,flat,translate,first
from .check_relieve_t017 import verify,failures
from .rim_cone_t017 import inspect
from .test_face_audit_t017 import dense

OUT = ROOT/'E094/discord1'
H = 'fe8db8315ed6ce1dc3533e6dedaa0f868bfc1a61022a5e26851a7a4e8dd508da'


def selected(k,r):
    return k.parent.name.startswith('cut_') and r['control']['action'] in ('shift','quartile')


def run():
    guard()
    src = verify(PREV,128,H)
    OUT.mkdir(parents=True)
    for tag,name,job,apex,seed,j in panel():
        guard()
        k = (OUT/tag/name).relative_to(OUT)
        c = src[k]['control']
        if not selected(k,src[k]):
            continue
        m = flat.sampled(job,seed)
        q,up,(v,f) = job[1:4]
        poses,action = translate(m,up,(v,f),q,guard)
        p = poses['selected']
        assert action==c['action'] and flat.displacement(m.up,p,np.eye(4))==c['full']['shift']
        assert first.possible(up,(v,f),p,guard)==c['block']
        flags = []
        for g in (f,f[::-1],f[np.random.default_rng(94001+j).permutation(len(f))]):
            flags.append(inspect(up,(v,g),p,guard)['hits']>0)
        row = dict(hits=flags,independent=dense(job,p,j))
        (OUT/tag).mkdir(exist_ok=True)
        write(OUT/tag/name,row)
    meta = seal(OUT)
    assert meta['n']==19
    write(OUT/'done.json',meta)
    print(meta)


def check():
    src = verify(PREV,128,H)
    data = verify(OUT,19)
    assert data.keys()=={k for k,r in src.items() if selected(k,r)}
    counts = Counter()
    for k,r in data.items():
        c = src[k]['control']
        assert len(r['hits'])==3
        assert not any(r['hits']) or c['block']
        counts[k.parent.name,c['block'],r['hits'][0],any(r['hits']),r['independent']>.5,
               tuple(sorted(failures(c['metrics']['shift'])))] += 1
    print('group/block/original/any/dense/issues',dict(counts))


if __name__=='__main__' and __debug__:
    run()
    check()
