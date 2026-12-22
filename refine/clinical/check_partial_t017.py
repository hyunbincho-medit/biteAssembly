"""Recompute decisions, pairing and error changes for the synthetic E046 panel."""
from collections import Counter
import json
import numpy as np
from .test_partial_t017 import SOURCE,ROOT,REFERENCE,MODES,guard,seal,errors


def read(p):
    return json.loads(p.read_text())


def pairs():
    guard()
    assert seal(SOURCE)==REFERENCE==read(SOURCE/'done.json')
    meta = seal(ROOT)
    assert meta['n']==124 and meta==read(ROOT/'done.json')
    original = {p.parent.name+'-'+p.stem:read(p) for p in SOURCE.glob('*/*.json')
                if read(p)['stage']=='ranked'}
    assert len(original)==31 and set(original)=={p.name for p in ROOT.iterdir() if p.is_dir()}
    for mode in MODES:
        guard()
        for key,ref in original.items():
            row = read(ROOT/key/(mode+'.json'))
            stats = row['mesh']
            assert 0<stats['valid_faces']<stats['faces']<=stats['original']
            assert (stats['faces']==stats['original'])==(mode=='reverse')
            assert errors(row)[:2]==errors(ref)[:2]
            yield mode,key,ref,row


def summary(a,z,baseline):
    return dict(n=len(a),rescued=int(((a>5)&(z<=5)).sum()),
                new=int(((a<=5)&(z>5)).sum()),worse=int((z>=a+.5).sum()),
                lost=int(((a>5)&(baseline<=5)&(z>5)).sum()),
                worse_base=int((z>=baseline+.5).sum()),
                mean=round(float(z.mean()),6),median=round(float(np.median(z)),6))


def run():
    data = list(pairs())
    print(seal(ROOT))
    failures = set()
    for mode in MODES:
        rows = [(k,r,t) for m,k,r,t in data if m==mode]
        a,b,c,r,z,base = np.array([errors(t)+[ref['after']] for _,ref,t in rows]).T
        print(mode,Counter((ref['action'],t['action']) for _,ref,t in rows))
        print('E041',summary(a,c,base),'E045',summary(a,z,base))
        changed = [(k,ref,t) for k,ref,t in rows if t['after']>=ref['after']+.5]
        failures.update(k for k,_,_ in changed)
        print('loss>=.5',Counter((ref['action'],t['action'],
              t.get('reason',t.get('vote',{}).get('first',{}).get('reason'))) for _,ref,t in changed))
    print('unique losses',len(failures))
    print('full',summary(a,base,base))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
