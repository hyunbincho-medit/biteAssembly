"""E007: characterize support at the archived initial poses. No case data in logs."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import resource

import numpy as np
from .batch import selected, available
from .pilot import ROOT, digest, load, save
from .relations import SRC, LEVELS
from .surface import Measure
from .support import inspect_pose, footprint
from .verify import read

OUT = ROOT/'E007/support1'
CONTROL = ROOT/'E004/guard3'


def one(job):
    i,paths,hashes,prior = job
    dst = OUT/f'{i:04}.json'
    if dst.exists():
        return len(json.loads(dst.read_text())['trials'])==3
    if (ROOT/'STOP').exists() or not available():
        return False
    assert [digest(p) for p in paths]==hashes
    mesh = Measure(load(paths,i),i)
    rows = []
    for level,x in zip(LEVELS,prior['trials'],strict=True):
        assert level==x['level']
        r = x['initial']
        a = footprint(*inspect_pose(mesh.up,mesh.un,mesh.mask,mesh.lower,np.array(r['pose'])))
        assert a['valid']==r['stats']['valid']
        assert abs(a['contact']*mesh.area/len(mesh.up)-r['stats']['contact_mm2'])<1e-6
        assert abs(a['neg05']*mesh.area/len(mesh.up)-r['stats']['suspected_mm2'])<1e-6
        rows.append(a)
    save(dst,dict(trials=rows,rss_kib=resource.getrusage(0).ru_maxrss))
    return True


def main():
    prior = read(CONTROL)
    assert len(prior)==100 and digest(SRC/'manifest.json')==json.loads((CONTROL/'manifest.json').read_text())['source']
    files = selected(0,100)
    hashes = json.loads((SRC/'manifest.json').read_text())['inputs']
    cfg = dict(source=digest(CONTROL/'manifest.json'), workers=4,
               prior=[digest(CONTROL/f'{i:04}.json') for i in range(100)],
               code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    m = OUT/'manifest.json'
    if m.exists():
        assert json.loads(m.read_text())==cfg
    else:
        save(m,cfg)
    print(datetime.now(),os.getpid(),digest(m),flush=True)
    jobs = [(i,p,hashes[i],prior[i]) for i,p in enumerate(files)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,ok in enumerate(pool.map(one,jobs),1):
            if not ok:
                raise SystemExit(75 if (ROOT/'STOP').exists() else 76)
            print(datetime.now(),i,'/100',flush=True)
    data = [json.loads((OUT/f'{i:04}.json').read_text()) for i in range(100)]
    out = {}
    for j,level in enumerate(LEVELS):
        xs = [r['trials'][j] for r in data]
        out[f'L{level}'] = {k:np.percentile([x[k] for x in xs if x[k] is not None],
                                          [10,25,50,75,90]).tolist() for k in xs[0]}
    save(OUT/'summary.json',out)
    save(OUT/'done.json',dict(n=100,manifest=digest(m),finished=str(datetime.now()),
                               max_worker_rss_kib=max(r['rss_kib'] for r in data)))


if __name__=='__main__':
    with (OUT/'run.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
