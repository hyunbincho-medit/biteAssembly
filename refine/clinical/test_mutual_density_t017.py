"""Uneven lower sampling. Pair the two decisions before scoring the identical set."""
from collections import Counter
from unittest.mock import patch
import numpy as np
from . import test_mutual_t017 as probe
from . import mutual_t017 as algorithm


def run(period):
    probe.guard()
    m,v,n = probe.flat(period)
    rng = np.random.default_rng(3802)
    keep = np.concatenate([rng.choice(np.flatnonzero(mask),count,replace=False)
                           for mask,count in ((v[:,0]<0,640),(v[:,0]>=0,125))])
    counts,overlap = Counter(),Counter()
    errors = []
    with patch.object(probe,'flat',return_value=(m,v[keep],n[keep])):
        for job in probe.cases(period,counts):
            starts = []
            def collect(*args):
                result = original(*args)
                starts.append(np.array(result))
                return result
            original = algorithm.starts
            with patch.object(algorithm,'starts',side_effect=collect):
                choices = [algorithm.propose(*job,probe.guard,mutual=flag) for flag in (True,False)]
            overlap['starts_differ'] += int(not np.array_equal(*starts))
            accepted = tuple(info['action']=='ranked' for p,info in choices)
            overlap['accept',accepted] += 1
            old = algorithm.displacement(m.up,job[-1],np.eye(4))
            new = [algorithm.displacement(m.up,p,np.eye(4)) for p,info in choices]
            errors.append(new)
            overlap['rescue',tuple(old>5>=x for x in new)] += 1
            for label,x in zip(('mutual','one_way'),new):
                overlap[label,'worse'] += int(x>old)
                overlap[label,'new'] += int(old<=5<x)
    assert sum(counts.values())==36
    print(period,dict(counts),dict(overlap),'mean',np.mean(errors,axis=0) if errors else None,flush=True)


if __name__=='__main__':
    for p in (3.5,4.5,5.5):
        run(p)
