"""Paired replay of E093 with a translation fallback for boundary vetoes."""
from collections import Counter
from unittest.mock import patch

from . import test_rim_holdout_t017 as panel
from . import rim_retry_t017 as retry
from .check_relieve_t017 import failures, verify

OUT = panel.ROOT / 'E095/retry1'
PREVIOUS = 'fe8db8315ed6ce1dc3533e6dedaa0f868bfc1a61022a5e26851a7a4e8dd508da'


def run():
    panel.guard()
    previous = verify(panel.OUT, 128, PREVIOUS)
    OUT.mkdir(parents=True)
    counts = Counter()
    for group, name, job, apex, seed, index in panel.panel():
        panel.guard()
        folder = OUT / group
        folder.mkdir(exist_ok=True)
        old = previous[(folder / name).relative_to(OUT)]
        with patch.object(panel.study, 'propose', retry.propose):
            row = panel.study.trial(job, apex, seed, index)
        assert old['action'] == 'rim' or old['action'] == row['action']
        if row['action'] != old['action']:
            assert row['action'] in ('shift', 'quartile')
            base = old['control']['metrics']['base']
            metrics = row['metrics']
            counts[group, 'changed'] += 1
            counts[group, 'unsafe_or_worse'] += int(bool(
                failures(metrics) or row['action'] != row['again'] or row['error'] is None
                or row['error'] > 1e-6 or row['independent'] > .5
                or row['cone']['cells'] or row['flipped']['cells']
                or row['drift'] > .4 or metrics['rmse'] >= base['rmse']
                or row['full'] >= old['control']['full']['base']))
        panel.write(folder / name, row)
    mark = panel.seal(OUT)
    assert mark['n'] == len(previous)
    panel.write(OUT / 'done.json', mark)
    verify(OUT, mark['n'], mark['sha256'])
    print(mark)
    for (group, key), count in sorted(counts.items()):
        print(group, key, count)
    print('advance', bool(counts['cut_lateral', 'changed'])
          and not any(count for (_, key), count in counts.items() if key == 'unsafe_or_worse')
          and not any(counts[group, 'changed'] for group in ('cut_L0', 'cut_L1', 'full_L0', 'full_L1')))


if __name__ == '__main__' and __debug__:
    run()
