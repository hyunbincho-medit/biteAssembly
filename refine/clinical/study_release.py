"""Frozen train ablation and separate validation for the release algorithm."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from bitedata import SPLIT_CSV
from bitedata.refine import apply
from meditmesh import DEFAULT_DATA_ROOT, DEFAULT_SETS_CSV
from .baseline import predict
from .batch import selected, available
from .gap import aggregate, CONTROL
from .pilot import ROOT, digest, load, perturb, rms, save, table
from .relations import PARAMS, SRC, LEVELS, frame, metrics, Measure
from .release import refine_pose
from .verify import read

LIMIT = datetime(2026,12,28,9,tzinfo=timezone(timedelta(hours=9))).timestamp()


def stop():
    return time.time()>=LIMIT or (ROOT/'STOP').exists()


def validation_pairs():
    split = table(SPLIT_CSV)
    rows = table(DEFAULT_SETS_CSV)
    choices = sorted(k for k in split if split[k]['split']=='val')
    assert len(choices)==428
    names = np.random.default_rng(801).permutation(choices)[:100]
    return [[Path(DEFAULT_DATA_ROOT)/k/rows[k][j+'_file'] for j in ('upper','lower')] for k in names]


def run_case(job):
    out,i,paths,hashes,plane,prior = job
    target = out/f'{i:04}.json'
    if target.exists():
        return len(json.loads(target.read_text())['trials'])==len(LEVELS)
    if stop() or not available():
        return False
    assert [digest(p) for p in paths]==hashes
    start = time.monotonic()
    data = load(paths,i)
    _,(up,low),(un,ln),(u,l) = data
    prep = time.monotonic()
    mesh = Measure(data,i)
    build = time.monotonic()-prep
    gt = np.linalg.inv(l)@u
    truth = apply(gt,up)
    gt_stats,mask,_ = mesh.evaluate(gt)
    if prior:
        assert gt_stats==prior['gt']
    controls,trials = [],[]
    rng = np.random.default_rng([1704 if prior else 802,i])
    axes = rng.normal(size=(2,3))
    axes /= np.linalg.norm(axes,axis=1,keepdims=True)
    for j,level in enumerate(LEVELS):
        if stop() or not available():
            return False
        initial = perturb(truth.mean(0),level,'both',*axes)@gt
        if prior:
            old = prior['trials'][j]
            assert old['level']==level
            np.testing.assert_allclose(initial,old['initial']['pose'],atol=1e-10,rtol=0)
            for key in ['initial','baseline']:
                assert abs(rms(apply(np.array(old[key]['pose']),up),truth)-old[key]['rmse'])<1e-9
        else:
            base,_ = predict(up,low,ln,initial)
            old = dict(level=level,initial=metrics(mesh,initial,truth,mask,plane,l),
                       baseline=metrics(mesh,base,truth,mask,plane,l))
        t0 = time.monotonic()
        pose,info = refine_pose(up,low,un,ln,mesh.mask,mesh.lower,initial)
        elapsed = time.monotonic()-t0
        if info.get('action')=='baseline':
            np.testing.assert_allclose(pose,old['baseline']['pose'],atol=1e-8,rtol=0)
        result = metrics(mesh,pose,truth,mask,plane,l)
        trials.append(dict(level=level,seconds=elapsed,info=info,result=result))
        controls.append(old)
    save(target,dict(trials=trials,controls=controls,gt=gt_stats,build=build,
                     total=time.monotonic()-start,rss_kib=resource.getrusage(0).ru_maxrss))
    return True


def summarize(rows):
    controls = [dict(trials=r['controls']) for r in rows]
    summary = aggregate(controls,rows)
    for j,level in enumerate(LEVELS):
        result = summary[f'L{level}']
        result['release'] = result.pop('gap')
        result['actions'] = dict(Counter(r['trials'][j]['info'].get('action','invalid') for r in rows))
        result['with_build_median'] = np.median([r['build']+r['trials'][j]['seconds'] for r in rows])
    return summary


def main(tag):
    out = ROOT/'E008'/tag
    train = tag=='release1'
    pairs = selected(0,100) if train else validation_pairs()
    assert len(pairs)==100
    original = read(CONTROL) if train else [None]*len(pairs)
    hashes = [[digest(p) for p in pair] for pair in pairs]
    if train:
        assert hashes==json.loads((SRC/'manifest.json').read_text())['inputs']
    else:
        train_hashes = json.loads((SRC/'manifest.json').read_text())['inputs']
        assert not set(map(tuple,hashes)).intersection(map(tuple,train_hashes))
    params = table(PARAMS)
    files = ['baseline','release','support','study_release','pilot','surface','batch',
             'relations','gap','verify','replay','stress']
    sources = [Path(__file__).with_name(k+'.py') for k in files]
    sources.extend(map(Path,['bitedata/refine.py','bitedata/sampling.py','meditmesh/reader.py']))
    config = dict(inputs=hashes, levels=list(LEVELS), split=digest(SPLIT_CSV),params=digest(PARAMS),
                  source=[digest(CONTROL/f'{i:04}.json') for i in range(100)] if train else None,
                  code={p.name:digest(p) for p in sources}, seed=1704 if train else 802, workers=4)
    if not train:
        frozen = json.loads((out.parent/'release1/manifest.json').read_text())
        assert config['code']==frozen['code'] and config['params']==frozen['params']
    manifest = out/'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==config
    else:
        save(manifest,config)
    print(datetime.now(),tag,os.getpid(),digest(manifest),flush=True)
    jobs = [(out,i,p,hashes[i],frame(params[p[0].parent.name]),original[i]) for i,p in enumerate(pairs)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,ok in enumerate(pool.map(run_case,jobs),1):
            if not ok:
                raise SystemExit(75 if stop() else 76)
            print(datetime.now(),tag,i,'/100',flush=True)
    rows = [json.loads((out/f'{i:04}.json').read_text()) for i in range(100)]
    save(out/'summary.json',summarize(rows))
    save(out/'done.json',dict(n=100,finished=str(datetime.now()),manifest=digest(manifest),
                               max_worker_rss_kib=max(r['rss_kib'] for r in rows)))


if __name__=='__main__':
    assert sys.argv[1] in ('release1','release_val1')
    with (ROOT/'E008'/'release.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(sys.argv[1])
