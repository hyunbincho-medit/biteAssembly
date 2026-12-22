"""Verify complete panel, same underlying decisions and per-mode outcomes."""
from collections import Counter,defaultdict
from itertools import product
from .test_rim_panel_t017 import PERIODS,AMPS,INDICES,MODES,OUT,verify_one,validate,guard,seal
from .check_rim_rescue_t017 import read,summarize


def check():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json')
    pending = set(OUT.glob('*/*.json'))
    stages = Counter()
    pairs,rows = defaultdict(list),defaultdict(list)
    for per,amp,i in product(PERIODS,AMPS,INDICES):
        guard()
        d = OUT/f'{per}-{amp}-{i}'
        skip = d/'skip.json'
        if skip.exists():
            pending.remove(skip)
            stage = read(skip)['stage']
            assert stage!='ranked'
            stages[stage]+=1
            continue
        stages['ranked']+=1
        fixed = set()
        for mode in MODES:
            path = d/(mode+'.json')
            pending.remove(path)
            z = read(path)
            a,b,r = z['base'],z['review'],z['rescue']
            fixed.add((a['old'],a['new']))
            verify_one(a,b)
            assert b['veto']==bool(r)
            if r:
                validate(b,r)
                rows[mode].append(r)
            pairs[mode].append((b['final'],r['after'] if r else b['final']))
        assert len(fixed)==1
    assert not pending and sum(stages.values())==64
    assert meta['n']==64+2*stages['ranked']
    print(meta,stages)
    for mode in MODES:
        print(mode,end=' ')
        if pairs[mode]:
            summarize(pairs[mode],rows[mode])
    return bool(stages['ranked']) and summarize(sum(pairs.values(),[]),sum(rows.values(),[]))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('advance',check())
