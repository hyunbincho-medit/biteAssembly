"""E033 recovery in a separate output tree after WSL restart."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import os
from pathlib import Path
from shutil import copyfile
from . import check_residual_t017 as audit
from .study_residual_t017 import (ROOT, OUT as SOURCE, PRIOR, STAGES, read, digest, save, report,
    require_resources, advance, finish, selected, PARAMS, table, frame, LEVELS, config, process)

OUT = ROOT/'E033/resume1'


def run():
    require_resources()
    assert __debug__ and not any(Path('/proc',str(p)).exists() for p in (17255,17257))
    assert not any((SOURCE/f).exists() for f in ('done.json','exit','repeat','screen/done.json'))
    assert (SOURCE/'pid').read_text().strip()=='17255'
    assert digest(SOURCE/'manifest.json')==audit.META
    cfg = config()
    assert cfg==read(SOURCE/'manifest.json')
    m = OUT/'manifest.json'
    assert not m.exists()
    copyfile(SOURCE/'manifest.json',m)
    assert digest(m)==audit.META
    meta = digest(m)
    print(datetime.now(),os.getpid(),meta,flush=True)
    params = table(PARAMS)
    scores = {}
    for tag,lo,hi in STAGES:
        assert config()==cfg and digest(m)==meta
        d = OUT/tag
        d.mkdir()
        jobs = [(d,i,p,cfg['inputs'][i-500],frame(params[p[0].parent.name]))
                for i,p in zip(range(lo,hi),selected(lo,hi),strict=True)]
        reused = 0
        if tag=='screen':
            missing = []
            for job in jobs:
                require_resources()
                _,i,pair,hashes,_ = job
                path = SOURCE/tag/f'{i:04}.json'
                if not path.exists():
                    missing.append(job)
                    continue
                before = digest(path)
                z = read(path)
                r = read(PRIOR/tag/path.name)
                assert z['controls']==r['controls']
                for k,c,b,t in zip(LEVELS,r['controls'],r['trials'],z['trials'],strict=True):
                    assert k==c['level']==b['level']==t['level']
                    if audit.verify(c,b,t):
                        audit.geometry(i,pair,hashes,c,t)
                copyfile(path,d/path.name)
                assert digest(d/path.name)==before==digest(path)
                reused += 1
                if reused%200==0:
                    print(datetime.now(),'verified',reused,flush=True)
            assert reused==len(list((SOURCE/tag).glob('[0-9]*.json')))==1093
            jobs = missing
            save(OUT/'origin.json',dict(source='E033/residual1',manifest=meta,reused=reused,
                 missing=len(jobs),worker=os.getpid(),code=digest(Path(__file__))))
            save(OUT/'progress.json',dict(stage=tag,within=reused,n=2400,completed=reused))
            print(datetime.now(),'reused',reused,'missing',len(jobs),flush=True)
        with ProcessPoolExecutor(max_workers=2) as pool:
            for n,_ in enumerate(pool.map(process,jobs),reused+1):
                require_resources()
                save(OUT/'progress.json',dict(stage=tag,within=n,n=2400,completed=lo-500+n))
                if n==1 or n%25==0:
                    print(datetime.now(),tag,n,flush=True)
        rows = [read(d/f'{i:04}.json') for i in range(lo,hi)]
        s = report(rows)
        ref = read(PRIOR/tag/'summary.json')
        for k,v in s.items():
            assert v['vs_anchor']['before']==ref[k]['vs_initial']['after']
        # The paired reference named vs_anchor in this shared schema is E022.
        ok = advance(s) and all(t['result']['stats']['suspected_mm2']<=t['previous']['stats']['suspected_mm2']
                                for r in rows for t in r['trials'])
        finish(d,meta,len(rows),s,ok)
        scores[tag] = s
        print(datetime.now(),tag,ok,digest(d/'summary.json'),flush=True)
        if not ok:
            break
    finish(OUT,meta,hi-500,scores,ok)
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    with (SOURCE/'worker.lock').open('r') as original, (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(original,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
