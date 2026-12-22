"""Verify E050 cases, panel coverage, failure types and loss of contact."""
from collections import Counter
import numpy as np
from .test_crop_holdout_t017 import OUT,MODES,PERIODS,guard,seal,verify_one
from .check_partial_t017 import read,summary


def collect():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json')
    expected = {f'{p}-{f}-{i:02}' for p in PERIODS for f in (0,1) for i in range(36)}
    assert len(expected)==216 and expected=={p.name for p in OUT.iterdir() if p.is_dir()}
    stages = Counter()
    rows = {m:[] for m in MODES}
    for d in sorted(p for p in OUT.iterdir() if p.is_dir()):
        guard()
        if (d/'skipped.json').exists():
            assert len(list(d.iterdir()))==1
            tag = read(d/'skipped.json')['stage']
            assert tag!='ranked'
            stages[tag]+=1
            continue
        stages['ranked']+=1
        errors = set()
        for m in MODES:
            data = read(d/(m+'.json'))
            r,t = data['base'],data['review']
            verify_one(r,t)
            rows[m].append((r,t))
            errors.add((r['old'],r['new']))
        assert len(errors)==1
    assert meta['n']==216+2*stages['ranked']
    print(meta,stages)
    return rows


def verify():
    ok,improved,veto,loss = True,False,0,0
    for mode,rows in collect().items():
        if not rows:
            return False
        guard()
        a,b,c,z = np.array([(r['old'],r['after'],r['final'],t['final']) for r,t in rows]).T
        gs = [(r['geometry'][0],t.get('geometry',r['geometry'][1])) for r,t in rows]
        pen = sum(y['suspected_mm2']>x['suspected_mm2'] for x,y in gs)
        lost = sum(x['contact_mm2']>0 and y['contact_mm2']==0 for x,y in gs)
        down = sum(y['contact_mm2']<x['contact_mm2'] for x,y in gs)
        n = sum(t['veto'] for r,t in rows)
        veto += n
        loss += lost
        diff = float(np.mean(z-b))
        s = summary(a,z,b)
        print(mode,'veto',n,'delta',round(diff,6),'pen_up',pen,'contact_down',down,'lost_contact',lost)
        print('E045',summary(a,b,b),'E049',summary(a,c,b),'E050',s)
        print('failures',Counter((r['action'],r['paired'],t['veto']) for r,t in rows
              if t['final']>=r['old']+.5 or r['old']<=5<t['final'] or r['old']>5>=r['after'] and t['final']>5))
        improved |= diff<0
        ok &= s['new']==s['worse']==s['lost']==pen==0 and diff<=0
    print('advance',ok and improved and veto>0 and not loss)
    return ok and improved and veto>0 and not loss


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    verify()
