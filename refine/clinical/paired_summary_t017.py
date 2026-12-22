"""Check archived paired bootstrap intervals from per-case differences, train only."""
from statistics import median
import sys
import numpy as np
from .check_trials_t017 import BASE,read,digest,guard


def bootstrap(delta):
    rng = np.random.default_rng(17)
    values = []
    for _ in range(20):
        guard()
        indices = rng.integers(0,len(delta),size=(100,len(delta)))
        values.extend(delta[indices].mean(axis=1))
    return np.percentile(values,[2.5,97.5])


def audit(tag):
    guard()
    root = BASE/tag
    assert (root/'exit').read_text().strip()=='0'
    done = read(root/'done.json')
    assert done['summary']==digest(root/'summary.json')
    assert done['manifest']==digest(root/'manifest.json')
    summary = read(root/'summary.json')
    if tag=='E017/dense1':
        summary = summary['replication']
        n = 800
    else:
        assert tag in ('E014/anchor1','E019/fresh1')
        n = 1200
    rows = []
    for j in range(n//400):
        folder = root/f'fresh{1+j}'
        check = read(folder/'done.json')
        assert check['n']==400 and check['manifest']==done['manifest']
        assert check['summary']==digest(folder/'summary.json')
        for i in range(1700+400*j,2100+400*j):
            guard()
            rows.append(read(folder/f'{i:04}.json'))
    reference = 'retain' if tag=='E014/anchor1' else 'previous'
    for j,k in enumerate(('L0','L4','L6')):
        s = summary[k]
        groups = [[r['controls'][j]['baseline'],r['trials'][j][reference],r['trials'][j]['result']] for r in rows]
        scores = np.round([[x['rmse'] for x in g] for g in groups],10)
        assert np.isfinite(scores).all()
        print(k,'under1',np.sum(scores<1,axis=0).tolist(),'mean',scores.mean(0).round(6).tolist(),
              'median',np.median(scores,axis=0).round(6).tolist(),'over5',np.sum(scores>5,axis=0).tolist())
        for col,label in [(0,'vs_baseline'),(1,'vs_retain' if reference=='retain' else 'vs_anchor')]:
            p = s[label]
            ci = bootstrap(scores[:,2]-scores[:,col])
            assert np.allclose(ci,p['mean_ci'],atol=1e-10,rtol=0)
            loss = np.array([g[2]['lost']-g[col]['lost'] for g in groups])
            assert p['loss_up']==sum(loss>0) and p['loss_down']==sum(loss<0)
            assert p['new5']==sum((scores[:,col]<=5)&(scores[:,2]>5))
            assert p['rescued5']==sum((scores[:,col]>5)&(scores[:,2]<=5))
            print(label,'CI',ci.round(6).tolist(),'new5/rescue',p['new5'],p['rescued5'],
                  'loss',p['loss_up'],p['loss_down'])
        print('contact',[[round(median(g[idx][m] for g in groups if g[idx][m] is not None),5)
                          for m in ('precision','recall')] for idx in (0,2)])
    print(tag,done['summary'])


if __name__=='__main__':
    audit(sys.argv[1])
