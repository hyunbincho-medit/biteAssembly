"""Read-only check for three interrupted observations. Never starts a job."""
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import time

ROOT = Path('refine/runs/T-017')
JOBS = {
    'E026/transfer1': (14320,14322,'96fe4df53e3ec997bd267fbc5c3b84368eec21af15cb13c3271780dddd0a71d3',
                       dict(parity=8,pilot=100,repeat=300)),
    'E029/center1': (17042,17044,'757531404651b6703d596936d7175468ca2513ea5bdcecdb5728833b0a6d3265',
                     dict(pilot=40,repeat=160)),
    'E033/residual1': (17255,17257,'1bdad2d60fa572fded44a0eb11effbdf25aa522576d3264cf70c2390b885e1b6',
                       dict(screen=1200,repeat=1200)),
}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def seal(d,n,meta):
    m = read(d/'done.json')
    assert m['n']==n and m['manifest']==meta and type(m['passed']) is bool
    assert digest(d/'summary.json')==m['summary']
    return m['passed'],m['summary']


def check(d,meta,stages):
    assert digest(d/'manifest.json')==meta
    assert (d/'exit').read_text().strip()=='0'
    marks = {}
    ok = True
    for tag,n in stages.items():
        if not ok:
            assert not (d/tag).exists()
            continue
        ok,h = seal(d/tag,n,meta)
        assert len(list((d/tag).glob('[0-9]*.json')))==n
        assert tag!='parity' or ok
        marks[tag] = h
    tag = list(marks)[-1]
    count = sum(stages[k] for k in marks)
    assert read(d/'progress.json')==dict(n=sum(stages.values()),stage=tag,within=stages[tag],completed=count)
    assert read(d/'summary.json')=={k:read(d/k/'summary.json') for k in marks}
    final,h = seal(d,count,meta)
    assert final==ok
    assert (d/'worker.log').read_text().splitlines()[-1].split()[-3:]==['complete',tag,str(ok)]
    return dict(marks=marks,summary=h,passed=ok)


def observe(d,wrapper,worker,meta,stages):
    pid = int((d/'pid').read_text())
    assert pid==wrapper
    live = [p for p in (wrapper,worker) if Path('/proc',str(p)).exists()]
    lock = (d/'worker.lock').stat()
    # Read kernel lock state without taking or releasing any lock.
    pattern = r'\b0*%x:0*%x:%d\b'%(os.major(lock.st_dev),os.minor(lock.st_dev),lock.st_ino)
    locked = bool(re.search(pattern,Path('/proc/locks').read_text(),re.I))
    progress = read(d/'progress.json')
    assert progress['stage'] in stages and type(progress['within']) is int
    log = (d/'worker.log').stat()
    rc = int((d/'exit').read_text()) if (d/'exit').exists() else None
    print(d.name,dict(pid=pid,live=live,locked=locked,stage=progress['stage'],within=progress['within'],
                      log_size=log.st_size,log_mtime=int(log.st_mtime),exit=rc))
    if live or locked or rc is None:
        print('unconfirmed')
    else:
        print(check(d,meta,stages))


def run():
    if not __debug__ or (ROOT/'STOP').exists() or time.time()>=1798416000:
        raise SystemExit(75)
    for key,params in JOBS.items():
        try:
            observe(ROOT/key,*params)
        except Exception as error:
            print(key,'UNKNOWN',type(error).__name__)


if __name__=='__main__':
    run()
