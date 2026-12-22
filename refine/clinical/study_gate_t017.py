"""E013 frozen train replay. Verify each upstream decision before selection."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time

from bitedata import SPLIT_CSV
from .contact_gate_t017 import fallback
from .study_motion import completed, require_resources, read
from .study_supported import OUT as SOURCE, SRC, BLOCKS, preserve, report
from .pilot import ROOT, digest, save
from .relations import PARAMS, LEVELS

OUT = ROOT/'E013/gate1'
EXPECTED = 'b8bef5c4146cadd4103d0bf6d23cf9761551c0c79410fb953854e92b91d10351'


def verify():
    cfg = completed(SOURCE, 1200)
    assert digest(SOURCE/'manifest.json') == EXPECTED
    assert digest(Path(__file__).with_name('study_supported.py')) == cfg['code']
    assert cfg['source'] == digest(SRC/'manifest.json')
    assert cfg['remaining'] == digest(ROOT/'E003/remaining/manifest.json')
    assert cfg['hashes'] == read(ROOT/'E003/remaining/manifest.json')['inputs'][:1200]
    assert len(set(map(tuple, cfg['hashes'] + read(SRC/'manifest.json')['inputs']))) == 1600
    assert cfg['split'] == digest(SPLIT_CSV) and cfg['params'] == digest(PARAMS)
    for k,v in read(SRC/'manifest.json')['code'].items():
        assert digest(Path(k) if '/' in k else Path(__file__).with_name(k)) == v
    checks = {}
    for tag in ('', *BLOCKS):
        folder = SOURCE/tag
        done = read(folder/'done.json')
        assert done['manifest'] == EXPECTED and done['summary'] == digest(folder/'summary.json')
        assert done['n'] == (400 if tag else 1200)
        if tag:
            assert len(list(folder.glob('[0-9][0-9][0-9][0-9].json'))) == 400
        checks[tag or 'all'] = done['summary']
    return checks


def transform(folder, name):
    parent = read(folder/name)
    raw = read(folder/'raw'/name)
    ref = read(folder/'raw/reference'/name)
    assert parent['controls'] == raw['controls'] == ref['controls']
    trials = []
    for j,(level,control,t,old,r) in enumerate(zip(
            LEVELS,parent['controls'],parent['trials'],raw['trials'],ref['trials'],strict=True)):
        assert level == control['level'] == t['level'] == old['level'] == r['level']
        first = r['info'].get('first',{})
        keep = preserve(first,old['info']['motion_mm'])
        assert keep == t['info']['fallback'] and t['retain'] == old['retain']
        assert t['result'] == (control['initial'] if keep else t['retain'])
        start = time.monotonic()
        chosen = fallback(keep, first.get('contact'))
        duration = time.monotonic()-start
        assert chosen == (keep and first['contact'] >= 35)
        trials.append(dict(level=level, result=control['initial'] if chosen else t['retain'],
                           retain=t['retain'],adaptive=t['adaptive'],prior=t['result'],
                           info=dict(fallback=chosen),seconds=duration))
    return dict(trials=trials,controls=parent['controls'])


def summarize(rows, source):
    require_resources()
    summary = report(rows)
    prior = read(source/'summary.json')
    for j,level in enumerate(LEVELS):
        key = f'L{level}'
        block = summary[key]
        group = [row['trials'][j] for row in rows]
        import numpy as np
        from .replay import paired
        score = paired(*[np.array([[t[k]['rmse']] for t in group]) for k in ('prior','result')])
        assert score['before'] == prior[key]['vs_initial']['after']
        block['vs_e012'] = score
        block['loss_down_initial'] = sum(t['result']['lost'] < row['controls'][j]['initial']['lost']
                                         for t,row in zip(group,rows))
    return summary


def run():
    require_resources()
    checks = verify()
    code = {k:digest(Path(__file__).with_name(k)) for k in
            ('study_gate_t017.py','contact_gate_t017.py','study_supported.py','replay.py','gap.py')}
    assert code['contact_gate_t017.py'] == 'b04bb88cf5660910cc53e50e110bd86493bd51fa714e062e0af5da18aa50c727'
    meta = OUT/'manifest.json'
    assert not meta.exists()
    save(meta,dict(code=code,source=EXPECTED,checks=checks,indices=[500,1700],contact=35))
    print(datetime.now(),os.getpid(),digest(meta),flush=True)
    merged = []
    for b,tag in enumerate(BLOCKS[1:]):
        d = OUT/tag
        d.mkdir()
        rows = []
        for i in range(500+b*400,900+b*400):
            require_resources()
            name = f'{i:04}.json'
            row = transform(SOURCE/tag,name)
            save(d/name,row)
            rows.append(row)
            n = i-499
            save(OUT/'progress.json',dict(stage=tag,completed=n,n=1200))
            if n%100 == 0 or n == 1:
                print(datetime.now(),tag,n,flush=True)
        save(d/'summary.json',summarize(rows,SOURCE/tag))
        save(d/'done.json',dict(n=len(rows),manifest=digest(meta),summary=digest(d/'summary.json')))
        merged.extend(rows)
    assert len(merged)==1200 and verify()==checks
    save(OUT/'summary.json',summarize(merged,SOURCE))
    require_resources()
    save(OUT/'done.json',dict(n=len(merged),manifest=digest(meta),summary=digest(OUT/'summary.json')))
    print(datetime.now(),'complete',flush=True)


if __name__ == '__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
