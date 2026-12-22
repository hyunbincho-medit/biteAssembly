"""Replay E038 synthetic decisions for E040 with frozen controls."""
import json
from hashlib import sha256
from collections import Counter
import numpy as np
from .test_area_vote_t017 import (OUT as BASE, guard, jobs, patch_sample,
                                  model, write, summarize)
from .prior_vote_t017 import challenge

OUT = BASE.parents[1]/'E040/synthetic1'


def run():
    guard()
    OUT.mkdir(parents=True)
    for flip in (False,True):
        for period in (3.5,4.5,5.5):
            sub = OUT/f'{int(flip)}-{period}'
            sub.mkdir()
            rows = []
            for i,(job,p,action) in enumerate(jobs(period,flip)):
                ref = json.loads((BASE/sub.name/f'{i:02}.json').read_text())
                assert action==ref['action']
                row = dict(action=action)
                m,_,_,_,prior = job
                if action=='ranked':
                    verdict = challenge(*patch_sample(m),m.lower,p,prior,guard)
                    old,new = [model.displacement(m.up,q,np.eye(4)) for q in (prior,p)]
                    assert old==ref['old'] and new==ref['new']
                    row.update(**verdict,old=old,new=new,raw=True)
                write(sub/f'{i:02}.json',row)
                rows.append(row)
            assert len(rows)==36
            print(sub.name,Counter(r['reason'] for r in rows if 'reason' in r),
                  *(summarize(rows,key) for key in ('raw','keep')),flush=True)
    files = sorted(OUT.glob('*/*.json'))
    assert len(files)==216
    write(OUT/'done.json',dict(n=len(files),sha256=sha256(b''.join(f.read_bytes() for f in files)).hexdigest()))


if __name__=='__main__':
    run()
