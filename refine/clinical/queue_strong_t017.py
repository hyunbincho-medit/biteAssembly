"""One-shot handoff for E019 only. An unmet research gate is a normal stop."""
from contextlib import redirect_stdout
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time

from .chain_t017 import WRAPPER, confirm
from .check_polar_t017 import audit
from .check_strong_t017 import audit as verify
from .replicate_strong_t017 import (OUT,PRIOR,EARLIER,PREVIOUS,config,read,gates,
                                    digest,require_resources)
QUEUE = OUT.parent/'queue1'
CODE = {
    'chain_t017.py': '26ccfadba8125e6a5a7a45a9c292681ccd83f417f07a0e6c17b9addee9b8682d',
    'replicate_strong_t017.py': '62f51cf0b7774f1729a36b528eccb26b1f72ee37f88b886f698eae8cd44c9572',
    'check_strong_t017.py': 'f97e9f23543d1a17114d8beac0ace6ed7244f2d540a46651a752d967504fd53d',
    'check_polar_t017.py': '679906f8bcdb6a1424f9dca21d222e0680e53189c014c71b979af04f460edf12',
    'check_tangent_t017.py': '77dedc46945f1133bf7ecdfd81c99c9a9923be5211846f3b8c9bd428a1f27be8',
    'check_strata_t017.py': 'cb1e80dea2f518cfc0b3b3b5e8e1d98c262d1f7a18d8ff9c048b6e8423168b1e',
    'study_strong_t017.py': '0be35ab51b7e12b3d9e3a7542a18812fc0d4ba0f3cb4c8e85f3b271361a651c3',
    'strong_t017.py': 'c249bee6c3b36e7b5921870eac0f34ddfedc5a06d6f4964abd9d753f95cb67cb',
    'study_tangent_t017.py': 'adadec34b6176d82a8c9f0e542a79dbc7153bddfa8d6f298d18346d63068793a',
    'tangent_t017.py': 'a32f0f03796de57cb1b3cc8653ab5eeb440fa13fa68212b5a6e059704699a950',
}


def validate():
    for k,h in CODE.items():
        assert digest(Path(__file__).with_name(k))==h
    assert not OUT.exists()
    assert digest(EARLIER/'manifest.json')==PREVIOUS
    require_resources()


def await_trial(folder,pid,module):
    if not (folder/'exit').exists():
        fd = os.pidfd_open(pid)
        try:
            assert Path(f'/proc/{pid}/cwd').resolve()==Path.cwd()
            assert module.encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
            assert int((folder/'pid').read_text())==pid
            print(datetime.now(),'waiting',pid,flush=True)
            while not select.select([fd],[],[],60)[0]:
                confirm()
                assert time.time()-(folder/'progress.json').stat().st_mtime<900
        finally:
            os.close(fd)
    confirm()
    assert (folder/'exit').read_text().strip()=='0'
    assert 'complete' in (folder/'worker.log').read_text().splitlines()[-1]
    with (folder/'worker.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)


def run():
    validate()
    await_trial(EARLIER,10513,'study_strong_t017')
    assert read(EARLIER/'progress.json')==dict(completed=1200,n=1200,stage='repeat',within=800)
    verify('pilot')
    verify('repeat')
    if not gates():
        print(datetime.now(),'repeat rejected',flush=True)
        return
    await_trial(PRIOR,6796,'study_anchor_t017')
    assert read(PRIOR/'progress.json')==dict(completed=2400,n=2400,stage='fresh3',within=400)
    audit('E014/anchor1',['fresh1','fresh2','fresh3'],1700,400)
    validate()
    config()
    confirm()
    require_resources()
    available = next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    if int(available.split()[1])<=12000000 or os.getloadavg()[0]>=8:
        raise SystemExit(76)
    OUT.mkdir()
    with (OUT/'worker.log').open('x') as log:
        child = subprocess.Popen(['bash','-c',WRAPPER,'t017',str(OUT),sys.executable,
                                  '-Bu','-m','refine.clinical.replicate_strong_t017'],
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
        (QUEUE/'manifest.json').write_text(json.dumps(dict(code=CODE,prior=PREVIOUS,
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
