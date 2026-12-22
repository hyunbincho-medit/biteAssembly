"""E044 synthetic replay restricted to the two E041-positive panels."""
import json
import numpy as np
from .test_phase_t017 import cases, inputs, seal, panels, guard
from . import test_veto_t017 as fresh
from .rigid_vote_t017 import decide

OUT = fresh.OUT.parent.parent/'E044'/'rigid1'
REFERENCE = '07e43581733ddbc82dd98cd3edd2ed46460145ac2d69c0b376b3edab78a13d66'


def jobs():
    assert seal(fresh.OUT)==dict(n=432,sha256=REFERENCE)
    for period in fresh.PERIODS:
        for flip in (False,True):
            d = fresh.OUT/f'{period}-{int(flip)}'
            for i,(m,b,p,action) in enumerate(fresh.jobs(period,flip)):
                path = d/f'{i:02}.json'
                ref = json.loads(path.read_text())
                assert ref['action']==action
                if ref.get('base'):
                    assert [panels.model.displacement(m.up,t,np.eye(4)) for t in (b,p)]==[ref['old'],ref['new']]
                    yield path.relative_to(fresh.OUT),ref,inputs(m,b,p,i)


def positives():
    for path,ref,args in cases():
        if ref['keep']:
            yield path,ref,args


def run():
    guard()
    OUT.mkdir(parents=True)
    for factory,n in ((jobs,12),(positives,22)):
        rows = []
        for path,ref,args in factory():
            row = decide(*args)
            source = ref.get('first',ref)
            assert row['first']['keep'] and all(v==source[k] for k,v in row['first'].items())
            row.update(action='ranked',old=ref['old'],new=ref['new'])
            (OUT/path.parent).mkdir(exist_ok=True)
            panels.write(OUT/path,row)
            rows.append(row)
            if len(rows)%5==0:
                print(len(rows),panels.summarize(rows,'keep'))
        assert len(rows)==n
        print(n,panels.summarize(rows,'keep'))
    meta = seal(OUT)
    assert meta['n']==34
    panels.write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    run()
