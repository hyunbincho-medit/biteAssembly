"""Verify paired decisions on E042 and E043. Print aggregates only."""
import json
from collections import Counter
import numpy as np
from .check_phase_t017 import check
from .check_replicate_t017 import accepted
from .test_veto_t017 import OUT, PREV, PERIODS, seal, guard


def verify(root):
    guard()
    summary = seal(root)
    assert summary==json.loads((root/'done.json').read_text())
    if root==OUT:
        assert summary['n']==432
        assert set(root.glob('*/*.json'))=={root/f'{t}-{b}'/f'{i:02}.json' for i in range(36)
                                           for t in PERIODS for b in range(2)}
    else:
        assert summary==dict(n=35,sha256='a8615abf5156970c46b91a402eb37fc58b011b1275016ba370e1e0b5de2f107b')
    reasons = Counter()
    arms = {k:[] for k in ('raw','base','both','veto')}
    changes = Counter()
    actions = Counter()
    for path in sorted(root.glob('*/*.json')):
        guard()
        r = json.loads(path.read_text())
        actions[r['action']]+=1
        if r['action']!='ranked':
            assert set(r)=={'action'}
            continue
        a,b = r['votes'] if root==PREV else (r['first'],r['second'])
        base = accepted(a)
        if root==OUT:
            assert (b is not None)==base
        both = veto = False
        if b is not None:
            assert all(a[k]==b[k] for k in ('score','contact','valid','deep','polished'))
            both = check(b) and base
            veto = base and bool(b['rivals']) and max(b['rivals'])<.98*a['polished']
        assert (base,both)==(r['base'],r['both'])
        assert root==PREV or veto==r['veto']
        old,new = r['old'],r['new']
        assert all(0<=v<np.inf for v in (old,new))
        reasons[a['reason'],b['reason'] if base else '-']+=1
        for k,keep in zip(arms,[True,base,both,veto]):
            y = new if keep else old
            arms[k].append([keep,old>5>=y,old<=5<y,y-old>=.5,y>old,y>5,y-old])
        if base and not veto:
            changes[old>5>=new,old<=5<new,new-old>=.5]+=1
    print(root.name,summary,actions,reasons,changes)
    for k,v in arms.items():
        x = np.array(v)
        print(k,x[:,:-1].sum(0).astype(int).tolist(),x[:,-1].mean(),np.median(x[:,-1]))


if __name__=='__main__':
    verify(PREV)
    verify(OUT)
