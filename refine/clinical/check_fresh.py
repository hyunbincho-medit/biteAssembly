"""Read-only aggregate verification of the fixed T-017 E009 validation block."""
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_text())


def check(folder):
    done = read(folder/'done.json')
    assert (folder/'exit').read_text().strip() == '0' and done['n'] == 100
    manifest = folder/'manifest.json'
    assert sha256(manifest.read_bytes()).hexdigest() == done['manifest']
    indices = read(manifest)['indices']
    assert indices == list(range(100, 200))
    summary = read(folder/'summary.json')
    pairs = [(read(folder/'reference'/f'{i:04}.json'), read(folder/f'{i:04}.json')) for i in indices]
    for j, key in enumerate(('L0', 'L4', 'L6')):
        groups = {name: [] for name in ('initial', 'baseline', 'release', 'retain')}
        for ref, row in pairs:
            control = ref['controls'][j]
            old, new = ref['trials'][j], row['trials'][j]
            assert old['level'] == new['level'] == control['level'] == int(key[1])
            assert new['result'] in (old['result'], control['baseline'])
            for name in ('initial', 'baseline'):
                groups[name].append(control[name])
            groups['release'].append(old['result'])
            groups['retain'].append(new['result'])
        values = {k: [round(x['rmse'], 10) for x in rows] for k, rows in groups.items()}
        result = {}
        for name, vals in values.items():
            assert all(map(isfinite, vals))
            delta = [round(y-x, 10) for x, y in zip(values['initial'], vals)]
            result[name] = dict(avg=mean(vals), med=median(vals), over5=sum(x>5 for x in vals),
                                ge1=sum(d>=1 for d in delta), worst=max(delta))
            if name == 'retain':
                continue
            after = values['retain']
            changes = [round(y-x, 10) for x, y in zip(vals, after)]
            check = summary[key]['vs_'+name]
            for tag, xs in (('before', vals), ('after', after)):
                assert isclose(check[tag]['mean'], mean(xs), abs_tol=1e-10)
                assert check[tag]['median'] == median(xs)
                assert check[tag]['over5'] == sum(x>5 for x in xs)
            assert check['ge1'] == sum(d>=1 for d in changes)
            assert check['max_delta'] == max(changes)
            contact = [y['lost']-x['lost'] for x, y in zip(groups[name], groups['retain'])]
            result[name]['loss_down_up'] = [sum(d<0 for d in contact), sum(d>0 for d in contact)]
        assert result['release']['loss_down_up'] == [summary[key][k] for k in ('less_lost', 'more_lost')]
        result['mean_ci_vs_baseline'] = summary[key]['vs_baseline']['mean_ci']
        print(key, json.dumps(result))


if __name__ == '__main__':
    check(Path('refine/runs/T-017/E009/fresh1'))
