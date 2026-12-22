"""E075. Diagnostic proposals only. Score all attempts on fresh face samples."""
from copy import copy
import numpy as np
from .test_aligned_depth_t017 import (OUT as SOURCE, inputs, guard, seal, write, read,
                                     accepted, screen, reframe, displacement)
from .test_region_keep_t017 import topology, sample
from .test_spike_t017 import apex_depth
from .relieve_t017 import proposals, warnings, rigid

OUT = SOURCE.parent.parent/'E075'/'relief1'
REF = 'f9425345ac29259d1313a553831f7d5cbb449934fc14a6a5ed5d701399a2327e'


def evaluate(job, poses, site, seed):
    m, _, upper, lower = job[:4]
    v, f = upper
    tri, _, good, _ = topology(v, f[:len(f)//2])
    dense = copy(m)
    dense.up, dense.un = sample(tri, good, seed, 4096)
    dense.mask = np.ones(4096, bool)
    truth = dense.evaluate(np.eye(4))[1]
    result = {}
    for name, p in poses.items():
        guard()
        assert rigid(p)
        stats, contact, valid = dense.evaluate(p)
        result[name] = dict(rmse=displacement(dense.up, p, np.eye(4)),
                            tp=int((contact & truth).sum()), fp=int((contact & ~truth).sum()),
                            total=int(truth.sum()), valid=int(valid.sum()), forward=stats['depth_mm'],
                            reverse=screen(upper, lower, p, guard), apex=apex_depth(upper, p, site))
    return result


def paired(job, q, seed, fn=proposals):
    signals = warnings(*job[2:4], q, guard)
    assert len(signals)==1
    poses = fn(job[0].up, q, signals[0])
    alt, u, l = reframe(job, seed)
    p = l@q@np.linalg.inv(u)
    other = warnings(*alt[2:4], p, guard)
    assert len(other)==1
    second = fn(alt[0].up, p, other[0])
    error = max(displacement(job[0].up, poses[k], np.linalg.inv(l)@second[k]@u)
                for k in poses)
    return poses, signals[0][0], error


def run():
    guard()
    assert seal(SOURCE)==read(SOURCE/'done.json')==dict(n=67, sha256=REF)
    OUT.mkdir(parents=True)
    for j, (group, key, job, q, ref, _) in enumerate(inputs(), 1):
        guard()
        folder = OUT/group
        folder.mkdir(exist_ok=True)
        filename = key.replace('/', '_')
        row = read(SOURCE/group/filename)
        assert accepted(ref)==row['accepted']
        r = dict(accepted=accepted(ref))
        if accepted(ref):
            signals = warnings(*job[2:4], q, guard)
            assert len(signals)==row['first']['deep']
            r['count'] = len(signals)
            if signals:
                poses, site, error = paired(job, q, 7501+j)
                metrics = evaluate(job, dict(base=q, rollback=job[5], **poses), site, [7502, j])
                assert abs(metrics['base']['apex']-row['apex'])<1.e-7
                r.update(error=error, metrics=metrics)
        write(folder/filename, r)
        if j%10==0:
            print('saved', j)
    meta = seal(OUT)
    assert meta['n']==67
    write(OUT/'done.json', meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
