"""Sensitivity to leaving out one defect location. These are repeated fixtures."""
from collections import Counter
import numpy as np
from .check_bounded_transfer_t017 import verify, OUT
from .test_guarded_relief_t017 import guard


def sensitivity(rows):
    assert len(rows)==32 and len(set(site for site,_,_ in rows))==8
    def effect(selection):
        return np.mean([delta for site,delta,rmse in selection])
    omit = [effect([r for r in rows if r[0]!=k]) for k in range(8)]
    grid = np.array([[d for site,d,_ in rows if site==k] for k in range(8)])
    assert grid.shape==(8,4)
    samples = np.random.default_rng(17).integers(0,8,(2000,8))
    ci = np.percentile(grid.mean(1)[samples].mean(1),[2.5,97.5])
    print('paired change, omit range, site bootstrap, mean RMSE delta',
          effect(rows),min(omit),max(omit),ci,np.mean([r[2] for r in rows]))


def check():
    guard()
    prev = OUT.parent.parent/'E075'/'relief1'
    a = verify(prev,67,'ba7f8cea737de097488e53ec1e53253af0b72e6811559852930828cca09acdd9')
    for group in ('first','failure','fresh'):
        trials = [r['metrics'] for p,r in a.items() if p.parent.name==group and 'metrics' in r]
        for key in ['shift','twist']:
            from .check_relieve_t017 import failures
            print(group,key,len(trials),sum(not failures(t[key]) for t in trials))
    rows = verify(OUT,48)
    pairs = []
    reasons = Counter()
    for p,r in rows.items():
        if p.name.endswith('-0.34.json'):
            continue
        site = int(p.name.split('-')[0])
        picked = ('contact','twist')
        before,after = r['previous'] in picked,r['now'] in picked
        pairs.append((site,int(after)-int(before),r['after']-r['before']))
        if before!=after:
            reasons[(r['previous'],r['now'])] += 1
    print('E080 change vs E078 in proposal frequency, E080 RMSE impact vs initial')
    sensitivity(pairs)
    print('changed decisions',dict(reasons))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    check()
