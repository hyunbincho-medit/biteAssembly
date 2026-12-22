"""Rebuild the four decisions from measurements and compare against frozen diagonals."""
from collections import Counter
from .check_relieve_t017 import verify
from .test_cross_sample_t017 import OUT, OLD, DENSE, NAMES, SITES, HEIGHTS, SHAPES


def reasons(option,i):
    r = option['mesh']
    a = option['gates'][i]
    assert 0<=a['retain']<=1 and 0<=a['valid']<=1 and a['drift']>=0
    return tuple(k for k,v in dict(drift=a['drift']>.4,contact=a['retain']<.6,
                 valid=a['valid']<.95,forward=a['forward']>0,
                 apex=r['apex'] is None or r['apex']>.5,
                 reverse=not r['valid'] or r['deep'] or r['oblique']).items() if v)


def replay(r,key,i):
    if not r:
        return 'multiple'
    options = r[key]
    return min([(round(options[k]['gates'][i]['drift'],9),k) for k in NAMES
                if not reasons(options[k],i)], default=(0,'review'))[1]


def check():
    data = verify(OUT,32)
    old = verify(OLD,112,'f80a8333fdc37d0d53962627dccd3394b165d15dbd5e8eb5eafed3ea3ef56bca')
    dense = verify(DENSE,48,'3495287279936fc2992656ecd009d9e16fd166481fb478b7381532473b777a74')
    assert set(map(str,data))=={f'{k}/{i}-{h}.json' for k in range(len(SHAPES))
                                for i in range(len(SITES)) for h in HEIGHTS[1:]}
    counts, blockers, switches = Counter(),Counter(),Counter()
    for p,r in data.items():
        decisions = [replay(r,t,j) for t in ('old','dense') for j in range(2)]
        ref = old[type(p)('fresh')/(p.parent.name+'-'+p.name)]['action']
        assert ref==dense[p]['previous']==decisions[0] and decisions[3]==dense[p]['now']
        counts[''.join('1' if d in NAMES else '0' for d in decisions)] += 1
        if not r:
            continue
        if decisions[3]=='review':
            blockers[tuple(reasons(r['dense'][k],1) for k in NAMES)] += 1
        if (decisions[0] in NAMES)!=(decisions[3] in NAMES):
            k = next(x for x in [decisions[0],decisions[3]] if x in NAMES)
            switches[k,reasons(r['old'][k],0),reasons(r['dense'][k],1)] += 1
    print('old-old old-dense dense-old dense-dense',dict(counts))
    print('dense review twist/contact',dict(blockers),'switches',dict(switches))
    assert sum(switches.values())==5


if __name__=='__main__' and __debug__:
    check()
