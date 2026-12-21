"""Independent E008 checks using only the standard library and archived outputs."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median
import sys


def verify(folder):
    done = json.loads((folder/'done.json').read_text())
    assert (folder/'exit').read_text().strip()=='0'
    assert sha256((folder/'manifest.json').read_bytes()).hexdigest()==done['manifest']
    assert done['n']==100
    rows = [json.loads((folder/f'{i:04}.json').read_text()) for i in range(100)]
    summary = json.loads((folder/'summary.json').read_text())
    for j,k in enumerate(('L0','L4','L6')):
        s = summary[k]
        old = [r['controls'][j] for r in rows]
        new = [r['trials'][j] for r in rows]
        assert all(x['level']==int(k[1]) for x in old+new)
        actions = Counter(x['info'].get('action','invalid') for x in new)
        assert dict(actions)==s['actions']
        vals = [round(t['result']['rmse'],10) for t in new]
        assert all(math.isfinite(v) for v in vals)
        for t,x in zip(new,old):
            action = t['info'].get('action')
            if action=='keep':
                assert t['result']['pose']==x['initial']['pose']
            if action=='baseline':
                assert math.isclose(t['result']['rmse'], x['baseline']['rmse'], abs_tol=1e-8)
        data = dict(actions=dict(actions),median=median(vals),mean=mean(vals),over5=sum(v>5 for v in vals))
        for ctl,score in [('initial','vs_initial'),('baseline','vs_baseline')]:
            c = [round(t[ctl]['rmse'],10) for t in old]
            delta = [round(b-a,10) for a,b in zip(c,vals)]
            ref = s[score]
            assert math.isclose(mean(vals),ref['after']['mean'],abs_tol=1e-10)
            assert ref['after']['median']==median(vals)
            assert ref['after']['over5']==data['over5']
            assert sum(d>=.5 for d in delta)==ref['ge05']
            assert sum(d>=1 for d in delta)==ref['ge1']
            assert sum(a<=5<b for a,b in zip(c,vals))==ref['new5']
            assert sum(b<=5<a for a,b in zip(c,vals))==ref['rescued5']
            data[ctl]=dict(median=median(c),mean=mean(c),over5=sum(v>5 for v in c),
                           severe=ref['ge1'],mean_ci=ref['mean_ci'],new5=ref['new5'],
                           worst=max(delta))
        data['seconds_with_build']=s['with_build_median']
        data['contact']={key:s['release'][key] for key in ['precision','recall','loss_increase','pen_increase']}
        print(k,json.dumps(data))


if __name__=='__main__':
    if sys.argv[1] not in ('release1','release_val1'):
        raise SystemExit(64)
    verify(Path('refine/runs/T-017/E008')/sys.argv[1])
