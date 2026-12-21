"""Run fixed, disjoint train batches with a shared lock and per-case restart."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime
from pathlib import Path
import json
import os
import resource
import shutil
import sys
import time

import numpy as np
from meditmesh import DEFAULT_DATA_ROOT, DEFAULT_SETS_CSV
from bitedata import SPLIT_CSV
from .pilot import ROOT, digest, inputs, load, lock, save, table
from .stress import axes
from .surface import measure

PHASES = {'directions1': ('E004', 0, 8), 'train100': ('E003', 0, 100),
          'train500': ('E003', 100, 500), 'remaining': ('E003', 500, 3411)}


def selected(start, end):
    split = table(SPLIT_CSV)
    rows = table(DEFAULT_SETS_CSV)
    pilot = {p.parent.name for p, _ in inputs(8)}
    train = sorted(k for k in split if split[k]['split'] == 'train' and k not in pilot)
    assert len(train) == 3411
    names = np.random.default_rng(1703).permutation(train)[start:end]
    return [[Path(DEFAULT_DATA_ROOT)/k/rows[k][j+'_file'] for j in ('upper','lower')] for k in names]


def available():
    lines = Path('/proc/meminfo').read_text().splitlines()
    free = int(next(x.split()[1] for x in lines if x.startswith('MemAvailable:')))
    return free > 5*1024**2 and shutil.disk_usage(ROOT).free > 8*1024**3


def one(tag, index, pair, hashes):
    if (ROOT/'STOP').exists() or not available():
        return False
    start = time.monotonic()
    if [digest(p) for p in pair] != hashes:
        raise ValueError('input changed')
    data = load(pair, index)
    try:
        row = (axes if tag == 'directions1' else measure)(data, index)
    except SystemExit as exc:
        if exc.code == 75:
            return False
        raise
    row.update(seconds=time.monotonic()-start, rss_kib=resource.getrusage(0).ru_maxrss)
    save(ROOT/PHASES[tag][0]/tag/f'{index:04}.json', row)
    return True


def batch(tag, workers=4):
    stage, start, end = PHASES[tag]
    out = ROOT/stage/tag
    out.mkdir(parents=True, exist_ok=True)
    if (out/'done.json').exists():
        raise RuntimeError('already complete')
    pairs = inputs(8) if tag == 'directions1' else selected(start, end)
    assert len(pairs) == end-start
    manifest = out/'manifest.json'
    details = dict(split=digest(SPLIT_CSV), sets=digest(DEFAULT_SETS_CSV),
                   inputs=[[digest(p) for p in pair] for pair in pairs])
    files = ['baseline', 'batch', 'pilot', 'stress', 'surface']
    code = [Path(__file__).with_name(k+'.py') for k in files]
    code += [Path('bitedata')/f for f in ('sampling.py','refine.py')]
    code += [Path('meditmesh/reader.py')]
    config = dict(tag=tag, workers=workers, start=start, end=end, sample_seed=17,
                  order_seed=17 if tag == 'directions1' else 1703,
                  code={p.name:digest(p) for p in code})
    if tag == 'directions1':
        if digest(manifest) != '60adabee801cdeabaee2324e7527788b7e713da652dad2d3ffa1d5876b34908a':
            raise ValueError('unexpected original manifest')
        old = json.loads(manifest.read_text())
        assert all(old[k]==v for k,v in details.items())
        assert all(digest(k)==v for k,v in old['code'].items())
        assert config['code']['surface.py']==json.loads((out.parent/'queue.json').read_text())['surface']
        extra = out/'batch.json'
        if extra.exists():
            assert json.loads(extra.read_text()) == config
        else:
            save(extra, config)
    else:
        details.update(config, n=len(pairs))
        if manifest.exists():
            assert json.loads(manifest.read_text()) == details
        else:
            save(manifest, details)
    prior = 0
    todo = []
    for i in range(start,end):
        p = out/f'{i:04}.json'
        if p.exists():
            assert 'seconds' in json.loads(p.read_text())
            prior += 1
        else:
            todo.append(i)
    runfile = out/'progress.json'
    state = dict(pid=os.getpid(), stage=tag, started=str(datetime.now()), n=len(pairs),
                 completed=prior, manifest=digest(manifest), workers=workers)
    save(runfile, state)
    print(datetime.now(), tag, 'starting', state, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {}
        stopped = False
        while pending or todo:
            if (ROOT/'STOP').exists() or not available():
                stopped = True
            while todo and not stopped and len(pending)<workers:
                i = todo.pop(0)
                pending[pool.submit(one, tag, i, pairs[i-start], details['inputs'][i-start])] = i
            if not pending:
                break
            for f in wait(pending, return_when=FIRST_COMPLETED).done:
                idx = pending.pop(f)
                if not f.result():
                    stopped = True
                    continue
                state['completed'] += 1
                state['updated'] = str(datetime.now())
                save(runfile, state)
                print(datetime.now(), tag, state['completed'], '/', len(pairs), flush=True)
    if state['completed'] != len(pairs):
        raise SystemExit(75 if (ROOT/'STOP').exists() else 76)
    save(out/'done.json', dict(n=len(pairs), finished=str(datetime.now()), manifest=digest(manifest),
                               start=start, end=end))
    print(datetime.now(), tag, 'done', flush=True)


if __name__ == '__main__':
    with lock():
        for name in sys.argv[1:]:
            if (ROOT/'STOP').exists():
                raise SystemExit(75)
            batch(name)
