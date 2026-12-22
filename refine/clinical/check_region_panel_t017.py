"""Verify all E065 conditions, separating repeated crops from distinct starts."""
from collections import Counter
from itertools import product
import numpy as np
from .test_region_panel_t017 import (guard,read,seal,OUT,PERIODS,AMPS,INDICES,MODES,
                                     validate,verify_one)


def check():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json')
    pending = set(OUT.glob('*/*.json'))
    counts = Counter()
    modes = {k:Counter() for k in MODES}
    recovered = set()
    ok = True
    for per,amp,i in product(PERIODS,AMPS,INDICES):
        guard()
        d = OUT/f'{per}-{amp}-{i}'
        skip = d/'skip.json'
        if skip.exists():
            pending.remove(skip)
            stage = read(skip)['stage']
            assert stage!='ranked'
            counts[stage]+=1
            continue
        counts['ranked']+=1
        fixed = set()
        for mode in MODES:
            path = d/(mode+'.json')
            pending.remove(path)
            z = read(path)
            a,b,r = z['base'],z['review'],z['decision']
            fixed.add((a['old'],a['new']))
            verify_one(a,b)
            c = modes[mode]
            c['keep']+=int(a['action']=='keep')
            c['veto']+=int(b['veto'])
            assert bool(r)==(b['veto'] and sum(t['veto'] for t in b['trials'])==1)
            if not r:
                continue
            c['entered']+=1
            stats = validate(b,r)
            c.update(stats)
            c[r['info']['reason']]+=1
            x,y = b['final'],r['after']
            assert 0<=y<np.inf
            c['before']+=x
            c['after']+=y
            if y<=5<x:
                recovered.add(d)
                c['saved']+=1
            old,new = b['geometry'],r['stats']
            bad = (y>x or new['contact_mm2']<old['contact_mm2'] or new['depth_mm']>old['depth_mm']
                   or new['suspected_mm2']>old['suspected_mm2'])
            c['bad']+=int(bad)
            ok &= not bad and not stats['false']
        assert len(fixed)==1
    assert not pending and sum(counts.values())==36 and meta['n']==36+counts['ranked']
    print(meta,counts,'distinct recovered',len(recovered))
    for mode,c in modes.items():
        if c['entered']:
            for key in ('before','after'):
                c[key]=round(c[key]/c['entered'],6)
        print(mode,dict(c))
    return ok and len(recovered)>=2


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('advance',check())
