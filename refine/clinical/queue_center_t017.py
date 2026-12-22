"""E029 one-shot dispatch on the verified E028 wrapper exit, with Host STOP checks."""
from contextlib import redirect_stdout
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from .chain_t017 import WRAPPER, confirm
from .queue_strong_t017 import await_trial
from .study_center_t017 import OUT, PRIOR, META, config, read, digest, require_resources
from .check_cache_t017 import audit, verify

QUEUE = OUT.parent/'queue1'
CODE = {
    'chain_t017.py': '26ccfadba8125e6a5a7a45a9c292681ccd83f417f07a0e6c17b9addee9b8682d',
    'queue_strong_t017.py': '548eb58db41a80c7f374dc0257551f8de85837eee643542e3307fb98a745fdba',
    'study_cache_t017.py': '1f150ccfad99dfd6feecf330c5c8bed0923802e79a4bb8a595f69970f7524a55',
    'check_cache_t017.py': '931e584eb5003bb10b2c87b330cdcbb57df203cd86834f095d8ebe6cfdc89503',
    'center_surface_t017.py': '473bbc934b86321012ed97901be043e62c0451dea359840a2ab4891b1c80af0f',
    'study_center_t017.py': 'a44d096ef77271bb77350f0979a8f72bcf3b3ee8ab4b52e59446fe611360eda7',
}


def validate():
    require_resources()
    assert not OUT.exists() and digest(PRIOR/'manifest.json')==META
    assert (PRIOR/'pid').read_text().strip()=='15927'
    for name,h in CODE.items():
        assert digest(Path(__file__).with_name(name))==h


def run():
    validate()
    await_trial(PRIOR,15927,'study_cache_t017')
    validate()
    verify()
    assert read(PRIOR/'progress.json')==dict(completed=200,n=200,stage='repeat',within=160)
    if not all(audit(PRIOR,META,tag) for tag in ('pilot','repeat')):
        print(datetime.now(),'rejected',flush=True)
        return
    config()
    validate()
    confirm()
    require_resources()
    available = next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    if int(available.split()[1])<=12000000 or os.getloadavg()[0]>=8:
        raise SystemExit(76)
    OUT.mkdir()
    with (OUT/'worker.log').open('x') as log:
        child = subprocess.Popen(['bash','-c',WRAPPER,'t017',str(OUT),sys.executable,
                                  '-Bu','-m','refine.clinical.study_center_t017'],
                                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                 start_new_session=True)
    print(datetime.now(),'dispatched',child.pid,flush=True)


def main():
    confirm()
    os.umask(0o077)
    QUEUE.mkdir()
    rc = 1
    with (QUEUE/'queue.lock').open('x') as lock, (QUEUE/'worker.log').open('x') as log:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (QUEUE/'supervisor.pid').write_text(str(os.getpid()))
        (QUEUE/'manifest.json').write_text(json.dumps(dict(code=CODE,prior=META,
                                            queue=digest(Path(__file__))),sort_keys=True))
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
