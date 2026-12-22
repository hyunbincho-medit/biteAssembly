"""E078. Denominators include all declined interventions."""
from collections import Counter
from .test_guarded_relief_t017 import OUT
from .check_relieve_t017 import verify,summarize,failures


def check():
    data = verify(OUT,112)
    ok = True
    for group,n in [('replay',48),('fresh',48),('double',16)]:
        rows = [r for p,r in data.items() if p.parent.name==group]
        assert len(rows)==n
        picked = []
        positive = wrong = diff = 0
        for r in rows:
            a = r['metrics']
            assert a['base']['apex'] is not None
            pos = a['base']['apex']>.5
            positive += pos
            diff += int(r['again']!=r['action'] or (r['error'] or 0.)>1.e-6)
            assert ('selected' in a)==(r['action'] in ('contact','twist'))
            if 'selected' in a:
                assert a['base']['reverse']['deep']==1
                assert a['base']['total']==a['selected']['total']
                picked.append(a)
                wrong += int(group=='double' or not pos or bool(failures(a['selected']))
                             or a['selected']['rmse']>.45 or r['error'] is None)
        print(group,positive,Counter(r['action'] for r in rows),'wrong',wrong,'frame',diff,
              'max',max(r['error'] or 0. for r in rows))
        if picked:
            summarize(picked, ('base','selected'))
        ok &= not wrong and not diff and (group=='double' or (positive==32 and len(picked)>=6))
    return ok


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    print('pass',check())
