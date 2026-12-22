"""One-time recovery only after the original queue fails on the raw trace angle."""
from contextlib import redirect_stdout
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import select
import time
from . import chain_t017 as prior
from .check_polar_t017 import audit, digest, read, BASE, angle, verify_midpoint, guard

OUT = BASE/'E015/queue2'
FIRST = '429e27e4311bf020ef0d7ac99de5706951c549d16481aaffa48c6fdd53fe4357'
CHECK = '679906f8bcdb6a1424f9dca21d222e0680e53189c014c71b979af04f460edf12'
JOBS = ('E015/recapture1','E014/quality3')


def check_files():
    prior.check_code()
    assert digest(Path(__file__).with_name('check_polar_t017.py'))==CHECK
    assert digest(prior.QUEUE/'manifest.json')==FIRST
    assert digest(Path(prior.__file__))==read(prior.QUEUE/'manifest.json')['chain']
    assert (prior.QUEUE/'supervisor.pid').read_text().strip()=='9013'
    assert not any((BASE/k).exists() for k in prior.JOBS)


def wait_for_first():
    check_files()
    if not (prior.QUEUE/'exit').exists():
        fd = os.pidfd_open(9013)
        try:
            assert Path('/proc/9013/cwd').resolve()==Path.cwd()
            assert b'refine.clinical.chain_t017' in Path('/proc/9013/cmdline').read_bytes()
            print(datetime.now(),'waiting for queue1',flush=True)
            while not select.select([fd],[],[],60)[0]:
                prior.confirm()
                assert time.time()-(prior.PRIOR/'progress.json').stat().st_mtime<900
        finally:
            os.close(fd)
    prior.confirm()
    assert (prior.QUEUE/'exit').read_text().strip()=='1'
    log = (prior.QUEUE/'worker.log').read_text()
    assert log.splitlines()[-1].endswith('AssertionError') and 'dispatched' not in log
    assert 'verified E014' not in log
    check_files()


def check_angle_failure():
    errors = 0
    for i in range(1700,2100):
        guard()
        row = read(prior.PRIOR/'fresh1'/f'{i:04}.json')
        for c,t in zip(row['controls'],row['trials'],strict=True):
            if t['info']['action']=='damp':
                a,b,d = c['initial']['pose'], t['retain']['pose'], t['result']['pose']
                verify_midpoint(a,b,d)
                errors += abs(angle(a,b)-2*angle(a,d))>1e-6
    assert errors==3
    print(datetime.now(),'confirmed raw trace discrepancies',errors,flush=True)


def chain():
    wait_for_first()
    p = prior.PRIOR
    assert (p/'exit').read_text().strip()=='0' and (p/'pid').read_text().strip()=='6796'
    assert read(p/'progress.json')==dict(completed=2400,n=2400,stage='fresh3',within=400)
    assert read(p/'done.json')['decision']=='completed'
    assert 'complete' in (p/'worker.log').read_text().splitlines()[-1]
    with (p/'worker.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        check_angle_failure()
        audit('E014/anchor1',['screen'],500,1200)
        audit('E014/anchor1',['fresh1','fresh2','fresh3'],1700,400)
    from .study_recapture_t017 import check_source
    check_source()
    check_files()
    print(datetime.now(),'verified E014',flush=True)
    for tag in JOBS:
        prior.launch(tag)


def main():
    prior.confirm()
    os.umask(0o077)
    OUT.mkdir()
    rc = 1
    with (OUT/'queue.lock').open('x') as lock, (OUT/'worker.log').open('x') as log:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (OUT/'supervisor.pid').write_text(str(os.getpid()))
        (OUT/'manifest.json').write_text(json.dumps(dict(prior=FIRST,check=CHECK,
                                     code=digest(Path(__file__)),jobs=JOBS),sort_keys=True))
        try:
            with redirect_stdout(log):
                chain()
            rc = 0
        except SystemExit as exc:
            rc = exc.code
            raise
        except Exception as exc:
            print(datetime.now(),type(exc).__name__,file=log)
            raise
        finally:
            (OUT/'exit').write_text(str(rc))


if __name__=='__main__':
    main()
