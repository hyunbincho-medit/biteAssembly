"""E083. Paired sensitivity across reused synthetic sites, not clinical CIs."""
import numpy as np
from .check_closure_relief_t017 import OUT,verify,family


def check(root=OUT,n=176,tags=('mild','large')):
    data = verify(root,n)
    for t in tags:
        parts = [[] for i in range(8)]
        for p,z in data.items():
            if p.parent.name!=t:
                continue
            v = family(z)
            parts[int(p.name.split('-')[1])].append(
                [v['after']['rmse']-v[k]['rmse'] for k in ('base','prior')])
        assert all(len(r)==4 for r in parts)
        delta = np.array(parts).mean(1)
        b = np.random.default_rng(17).integers(8,size=(2000,8))
        sample = delta[b].mean(1)
        loo = (delta.sum(0)-delta)/7
        print(t,'delta vs base/E078',delta.mean(0).round(6),
              'site bootstrap',np.percentile(sample,[2.5,97.5],axis=0).round(6),
              'leave one range',np.array([loo.min(0),loo.max(0)]).round(6))


if __name__=='__main__' and __debug__:
    check()
