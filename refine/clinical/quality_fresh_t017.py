"""D-027: evaluation-only gap strata for the frozen E014 replication."""
from datetime import datetime
import fcntl
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from .quality_t017 import audit_legacy, points, summarize, freeze
from .quality_retry_t017 import parameters
from .study_recapture_t017 import check_source, PRIOR
from .study_motion import completed, read, require_resources
from .pilot import ROOT, digest, save
from .batch import selected
from .relations import PARAMS, LEVELS

OUT = ROOT/'E014/quality3'


def config():
    require_resources()
    cfg,checks = check_source()
    previous = ROOT/'E014/quality2'
    meta = completed(previous,1200)
    assert digest(previous/'manifest.json')=='19252f0cf7827d874ce6718d6e800b754c601810b42e678380023097e48a575a'
    assert freeze()['code']==meta['code']
    assert digest(Path(__file__).with_name('quality_retry_t017.py'))==meta['reader']
    return dict(inputs=cfg['inputs'][1200:],split=cfg['split'],params=cfg['params'],checks=checks,
                code=digest(Path(__file__)),anchor=digest(PRIOR/'summary.json'),seed=0,threshold=.5)


def collect(i,gap):
    folder = PRIOR/f'fresh{1+(i-1700)//400}'
    r = read(folder/f'{i:04}.json')
    trials = {}
    for level,c,t in zip(LEVELS,r['controls'],r['trials'],strict=True):
        assert c['level']==t['level']==level
        values = dict(initial=c['initial'],baseline=c['baseline'],e009=t['retain'],e014=t['result'])
        trials[f'L{level}'] = {k:[round(x['rmse'],10),x['lost']] for k,x in values.items()}
    return dict(gap=gap,floating=gap>.5,trials=trials)


def run():
    cfg = config()
    meta = OUT/'manifest.json'
    assert not meta.exists()
    save(meta,cfg)
    print(datetime.now(),os.getpid(),digest(meta),flush=True)
    params = parameters(PARAMS)
    audit_legacy(params)
    pairs = selected(1700,2900)
    assert len(pairs)==1200
    for n,(pair,hashes) in enumerate(zip(pairs,cfg['inputs'],strict=True),1):
        require_resources()
        assert [digest(p) for p in pair]==hashes
        name = pair[0].parent.name
        up,low = points(name,params[name])
        gap = float(cKDTree(low.astype(float)).query(up.astype(float))[0].min())
        assert np.isfinite(gap) and gap>=0
        i = 1699+n
        save(OUT/f'{i:04}.json',collect(i,gap))
        save(OUT/'progress.json',dict(completed=n,n=1200))
        if n==1 or n%50==0:
            print(datetime.now(),n,flush=True)
    assert cfg==config() and cfg==read(meta)
    rows = [read(OUT/f'{i:04}.json') for i in range(1700,2900)]
    summary = dict(all=summarize(rows))
    for flag,key in ((False,'le05'),(True,'gt05')):
        part = [r for r in rows if r['floating']==flag]
        summary[key] = summarize(part) if part else dict(n=0)
    assert summary['le05']['n']+summary['gt05']['n']==1200
    for k,s in read(PRIOR/'summary.json').items():
        full = summary['all']['levels'][k]['e014']
        assert abs(full['mean']-s['vs_initial']['after']['mean'])<1e-9
        assert full['vs_initial']['ge1']==s['vs_initial']['ge1']
    require_resources()
    save(OUT/'summary.json',summary)
    save(OUT/'done.json',dict(n=1200,manifest=digest(meta),summary=digest(OUT/'summary.json')))
    print(datetime.now(),'complete',flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
