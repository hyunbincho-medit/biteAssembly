"""E085. Full paired RMSE and contact sensitivity to site composition."""
import numpy as np
from .check_relieve_t017 import verify,failures
from .test_quartile_relief_t017 import OUT,flat,tilt


def stats(r):
    return np.array([r['rmse'],r['tp']/r['total']])


def check():
    data = verify(OUT,158)
    old = {}
    for root,n,tags in [(flat.OUT,176,('mild','large')),(tilt.OUT,96,('tilt','lateral'))]:
        old.update({p:r for p,r in verify(root,n).items() if p.parent.name in tags})
    for tag in ('mild','large','tilt','lateral','new_tilt','new_lateral'):
        group = data if tag.startswith('new_') else old
        sites = [[] for _ in range(8)]
        extra,miss = 0,0
        for p,r in group.items():
            if p.parent.name!=tag:
                continue
            a = r['metrics']
            before = a.get('selected',a['base'])
            after = before
            if p in data and data[p]['action']=='quartile':
                before = a['base']
                after = data[p]['metrics']['selected']
                extra += 1
                miss += int(bool(failures(a['truth'])))
            sites[int(p.name.split('-')[1])].append([stats(x) for x in (a['base'],a['prior'],before,after)])
        assert all(len(s)==4 for s in sites)
        x = np.array(sites)
        diff = (x[:,:,3,0]-x[:,:,2,0]).mean(1)
        idx = np.random.default_rng(17).integers(8,size=(2000,8))
        print(tag,'new/ref warned',extra,miss,'mean rmse/recall',x.mean((0,1)).T.round(6),
              'additional delta',round(diff.mean(),6),'site CI',
              np.percentile(diff[idx].mean(1),[2.5,97.5]).round(6))


if __name__=='__main__' and __debug__:
    check()
