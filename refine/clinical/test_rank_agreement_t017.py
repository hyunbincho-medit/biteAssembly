"""Synthetic diagnostic only. Measure confirmation of an E019 singleton."""
from collections import Counter
from unittest.mock import patch
import numpy as np
from . import test_rank_conflict_t017 as probe
from .normal_rank_t017 import propose, displacement


def run(period):
    counts = Counter()
    replay = probe.replay

    def observe(m,v,n,start,prior):
        record = replay(m,v,n,start,prior)
        if record is None or record[0]!='single':
            return record
        p = record[1]
        q,info = propose(m,v,n,start,prior,probe.guard)
        same = info['action']=='ranked' and displacement(m.up,p,q)<=.5
        label = 'agree' if same else 'differ' if info['action']=='ranked' else 'no_candidate'
        old,new = [displacement(m.up,x,np.eye(4)) for x in (prior,p)]
        counts[label,'n'] += 1
        counts[label,'ge1'] += int(new>=old+1)
        counts[label,'rescued'] += int(old>5>=new)
        counts[label,'new'] += int(old<=5<new)
        return record

    with patch.object(probe,'replay',side_effect=observe):
        probe.run(period)
    assert sum(v for (_,key),v in counts.items() if key=='n')==(16 if period==4 else 19)
    print(period,'agreement',dict(counts),flush=True)


if __name__=='__main__':
    for period in (4.,5.):
        run(period)
