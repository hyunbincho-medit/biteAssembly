"""Recompute E044 rollbacks only, preserving all E044 acceptances."""
from collections import Counter
import json
import numpy as np
from .test_rigid_vote_t017 import OUT as PREV, fresh, guard, seal, panels
from .test_phase_t017 import inputs
from .replace_t017 import replace, displacement

OUT = PREV.parent.parent/'E045'/'replace1'
REFERENCE = 'ae847a8fd55c4639ed045c76ababf77d1698b056408b5db2e78c7c33ff761edd'


def regenerate(d):
    if d.name[0].isdigit():
        period,flip = d.name.split('-')
        yield from fresh.jobs(float(period),bool(int(flip)))
    else:
        tag,flip,period = d.name.split('-')
        gen = dict(synthetic1=panels.first.jobs,noise1=panels.second.jobs,tilt1=panels.jobs)[tag]
        for job,p,action in gen(float(period),bool(int(flip))):
            yield job[0],job[-1],p,action


def run():
    guard()
    assert seal(PREV)==dict(n=34,sha256=REFERENCE)
    OUT.mkdir(parents=True)
    counts = Counter()
    for d in sorted(p for p in PREV.iterdir() if p.is_dir()):
        target = OUT/d.name
        target.mkdir()
        needed = {}
        for path in d.glob('*.json'):
            ref = json.loads(path.read_text())
            if ref['keep']:
                panels.write(target/path.name,dict(action='keep',after=ref['new']))
            else:
                needed[int(path.stem)] = ref
        if not needed:
            continue
        for i,(m,b,p,action) in enumerate(regenerate(d)):
            if i not in needed:
                continue
            assert action=='ranked'
            initial = b.copy()
            initial[2,3] = -.9
            result,info = replace(m,initial,*inputs(m,b,p,i))
            ref = needed.pop(i)
            assert [displacement(m.up,t,np.eye(4)) for t in (b,p)]==[ref['old'],ref['new']]
            after = displacement(m.up,result,np.eye(4))
            counts[info['reason'],ref['old']>5>=after,ref['old']<=5<after,after-ref['old']>=.5]+=1
            panels.write(target/f'{i:02}.json',dict(**info,after=after))
            if not needed:
                break
        assert not needed
    meta = seal(OUT)
    assert meta['n']==34 and sum(counts.values())==7
    panels.write(OUT/'done.json',meta)
    print(counts,meta)


if __name__=='__main__':
    run()
