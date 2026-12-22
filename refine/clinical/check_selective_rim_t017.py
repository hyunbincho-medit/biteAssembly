"""Check E061 against E045 alone and its independently sealed E058 decisions."""
from collections import Counter
import numpy as np
from .test_selective_rim_t017 import OUT,PANEL,PREV,VETO,SOURCE,guard,read,seal,MODES,SECOND


def reference(p):
    if p.parent.name in MODES:
        a = read(SOURCE/p.parent.name/p.name)
        b = read(VETO/p.parent.name/p.name)
        r = read(PREV/VETO.name/(p.parent.name+'-'+p.name)) if b['veto'] else None
    else:
        z = read(PANEL/p.stem/(p.parent.name+'.json'))
        a,b,r = z['base'],z['review'],z['rescue']
    return a,b,r


def check():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json') and meta['n']==105
    print(meta)
    ok,better,tail,loss = True,False,0,0
    for mode in MODES+SECOND:
        guard()
        values,seconds = [],[]
        actions = Counter()
        for p in sorted((OUT/mode).glob('*.json')):
            a,b,r = reference(p)
            z = read(p)
            if a['action']!='keep':
                expected = 'unchanged'
            elif not b['veto']:
                expected = 'keep'
            elif r['info']['reason']=='accepted':
                expected = 'rescue'
            else:
                expected = 'rollback'
            assert expected==z['action'] and bool(r)==b['veto']
            assert z['after']==(r['after'] if r else a['after'])
            x,y = a['geometry'][0],z['geometry']
            assert y==(r['result'] if r else x)
            if expected!='unchanged':
                assert 0<z['seconds']<np.inf
                seconds.append(z['seconds'])
            actions[expected]+=1
            values.append([a['after'],z['after'],x['contact_mm2'],y['contact_mm2'],
                           y['depth_mm']-x['depth_mm'],y['suspected_mm2']-x['suspected_mm2']])
        assert len(values)==(31 if mode in MODES else 4)
        x,y,c,d,h,s = np.array(values).T
        assert np.isfinite(values).all()
        lost = int(((c>0)&(d==0)).sum())
        loss+=lost
        tail+=int(((x>5)&(y<=5)).sum())
        better |= bool((y<x).any())
        ok &= bool((y<=x).all() and (h<=0).all() and (s<=0).all())
        print(mode,dict(actions),[(float(round(v.mean(),6)),float(round(np.median(v),6)),int((v>5).sum()))
                                  for v in (x,y)],'worse',int((y>x).sum()),'contact_down',int((c>d).sum()),
              'lost',lost,'contact_up',int((d>c).sum()),'pen_up',int(((h>0)|(s>0)).sum()),
              'seconds',round(float(np.mean(seconds)),3) if seconds else None)
    print('explore',ok and better and tail>0,'lost',loss)
    return ok and better and tail>0 and loss==0


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('advance',check())
