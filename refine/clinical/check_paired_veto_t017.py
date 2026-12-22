"""Validate E050 replays against E044 stored rivals and aggregate by condition."""
import numpy as np
from .test_paired_veto_t017 import guard,OUT,MODES,seal,SOURCE,REFERENCE,read
from .check_paired_vote_t017 import validate,summary


def verify_one(r,t):
    validate(r)
    if r['action']!='keep':
        assert t==dict(final=r['final'],veto=False)
        return
    assert t['n']==r['n']
    grid = r['vote']['extra']['grids']
    expected = {(phase,j):item for phase,g in zip((0,15),grid) for j,item in enumerate(g)
                if item and item['distance']>=2}
    veto = False
    for trial in t['trials']:
        item = expected.pop((trial['phase'],trial['rank']))
        assert item['distance']==trial['d'] and item['initial']==trial['score']
        assert len(trial['shared'])==2
        strong = True
        for j,s in enumerate(trial['shared']):
            x,y = s['target'],s['winner']
            assert 0<=s['n']<=min(x['valid'],y['valid'])<=t['n']-512*j
            assert 0<=y['contact']<=s['n'] and 0<=y['deep']<=s['n']
            assert 0<=x['score']<=1.000001 and 0<=y['score']<=1.000001
            strong &= (s['n']>=50 and y['contact']>=18 and not y['deep'] and
                       x['score']<y['score']*.98)
        assert strong==trial['veto']
        veto |= strong
    assert not expected and t['veto']==veto
    assert t['final']==(r['old'] if veto else r['final'])
    if not veto:
        assert t['geometry']==r['geometry'][1]


def verify():
    guard()
    assert seal(SOURCE)==REFERENCE==read(SOURCE/'done.json')
    meta = seal(OUT)
    assert meta['n']==93 and meta==read(OUT/'done.json')
    print(meta)
    ok = True
    for mode in MODES:
        guard()
        values = []
        flagged = []
        comparable = []
        for p in (SOURCE/mode).glob('*.json'):
            r,t = read(p),read(OUT/mode/p.name)
            verify_one(r,t)
            values.append((r['old'],r['final'],t['final']))
            if t['veto']:
                flagged.append((r,t))
            if 'trials' in t:
                comparable.append(t)
        assert len(values)==31
        a,b,z = np.array(values).T
        s = summary(a,z,b)
        delta = float(np.mean(z-b))
        def count(key,sign):
            return sum(sign*(t['geometry'][key]-r['geometry'][1][key])>0 for r,t in flagged)
        pen = count('suspected_mm2',1)
        print(mode,'audits',len(comparable),'veto',len(flagged),'improved',int((z<b).sum()),
              'worsened',int((z>b).sum()),'pen_up',pen,'contact_down',count('contact_mm2',-1),
              'delta',round(delta,6),s)
        ok &= not pen and delta<=0 and s['lost']==s['new']==s['worse']==0 and (mode!='negative' or delta<0)
    print('advance',ok)
    return ok


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    verify()
