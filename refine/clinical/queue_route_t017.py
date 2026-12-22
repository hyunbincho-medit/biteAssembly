"""One-shot dependency on the existing E020 worker. No timer or retries."""
from contextlib import redirect_stdout
from datetime import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from .queue_strong_t017 import await_trial,confirm,WRAPPER
from .route_holdout_t017 import OUT,BOUND,validate,gates,config,require_resources,digest,save,read
from .check_bounded_t017 import audit

QUEUE = OUT.parent/'queue1'
CODE = {
    'queue_strong_t017.py':'548eb58db41a80c7f374dc0257551f8de85837eee643542e3307fb98a745fdba',
    'check_bounded_t017.py':'aec202085e1f3414dd714bb5d746920ffc5a0f6d73e05a6b4089232db93783ca',
    'chain_t017.py':'26ccfadba8125e6a5a7a45a9c292681ccd83f417f07a0e6c17b9addee9b8682d',
    'study_route_t017.py':'ddcabca3bade074f5c237933f73f620a96d9c8e1b6a80daf2a6a9f8854ce943b',
    'route_holdout_t017.py':'735b6f1793ae48291148e5f67e8b057cad19fa15bdad24103e004644d7325bfe',
}


def check():
    for k,h in CODE.items():
        assert digest(Path(__file__).with_name(k))==h
    assert not OUT.exists()
    assert (BOUND/'pid').read_text().strip()=='11565'
    validate()


def run():
    check()
    await_trial(BOUND,11565,'study_bounded_t017')
    assert read(BOUND/'progress.json')==dict(stage='holdout',within=511,completed=2911,n=2911)
    audit('holdout')
    if not gates():
        print(datetime.now(),'E020 rejected',flush=True)
        return
    check()
    config()
    confirm()
    require_resources()
    available = next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    if int(available.split()[1])<=12000000 or os.getloadavg()[0]>=8:
        raise SystemExit(76)
    OUT.mkdir()
    with (OUT/'worker.log').open('x') as f:
        p = subprocess.Popen(['bash','-c',WRAPPER,'t017',str(OUT),sys.executable,
                              '-Bu','-m','refine.clinical.route_holdout_t017'],
                             stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                             start_new_session=True)
    print(datetime.now(),'dispatched',p.pid,flush=True)


def main():
    confirm()
    os.umask(0o077)
    QUEUE.mkdir()
    rc = 1
    with (QUEUE/'queue.lock').open('x') as lock, (QUEUE/'worker.log').open('x') as log:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (QUEUE/'supervisor.pid').write_text(str(os.getpid()))
        save(QUEUE/'manifest.json',dict(code=CODE,prior=11565,queue=digest(Path(__file__))))
        try:
            with redirect_stdout(log):
                run()
            rc = 0
        except SystemExit as exc:
            rc = exc.code
            raise
        except Exception as exc:
            print(datetime.now(),type(exc).__name__,file=log)
            raise
        finally:
            (QUEUE/'exit').write_text(str(rc))


if __name__=='__main__':
    main()
