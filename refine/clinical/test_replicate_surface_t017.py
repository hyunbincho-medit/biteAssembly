"""Sensitivity of E041 to full surface sampling, including irrelevant faces."""
from hashlib import sha256
import json
import numpy as np
from . import test_replicate_t017 as panels
from .study_replicate_t017 import decide
from .check_replicate_t017 import accepted, guard

OUT = panels.OUT/'surface1'


def geometry(m):
    tri = m.lower.tri
    low,f = np.unique(tri.reshape(-1,3),axis=0,return_inverse=True)
    f = f.reshape(-1,3)
    x,y,_ = tri.mean(1).T
    g = f[(abs(x)<=14)&(abs(y)<=5),::-1]
    v = low+[0.,0.,.1]
    return (np.vstack((v,v+[0.,0.,7.])),np.vstack((g,g+len(v)))),(low,f)


def run():
    guard()
    OUT.mkdir()
    conditions = [('synthetic1',panels.first.jobs,(False,True),(3.5,4.5,5.5)),
                  ('noise1',panels.second.jobs,(False,),(3.25,3.75)),
                  ('tilt1',panels.jobs,(True,),(3.4,4.2))]
    for tag,generate,flips,periods in conditions:
        for flip in flips:
            for period in periods:
                parent = panels.OUT/tag/f'{int(flip)}-{period}'
                d = OUT/f'{tag}-{parent.name}'
                d.mkdir()
                rows = []
                for i,(job,p,action) in enumerate(generate(period,flip)):
                    ref = json.loads((parent/f'{i:02}.json').read_text())
                    assert action==ref['action']
                    row = dict(action=action)
                    if action=='ranked':
                        m,_,_,_,prior = job
                        vote = decide(*geometry(m),500+i,prior,p)
                        old,new = [panels.model.displacement(m.up,q,np.eye(4)) for q in (prior,p)]
                        assert (old,new)==(ref['old'],ref['new'])
                        if vote['n']>=50:
                            accepted(vote)
                        row.update(**vote,old=old,new=new,original=ref['keep'])
                    panels.write(d/f'{i:02}.json',row)
                    rows.append(row)
                assert len(rows)==36
                print(d.name,*(panels.summarize(rows,k) for k in ('original','keep')),
                      'switches',sum(r['keep']!=r['original'] for r in rows if 'keep' in r),flush=True)
    files = sorted(OUT.glob('*/*.json'))
    assert len(files)==360
    panels.write(OUT/'done.json',dict(n=len(files),sha256=sha256(b''.join(f.read_bytes() for f in files)).hexdigest()))


if __name__=='__main__':
    run()
