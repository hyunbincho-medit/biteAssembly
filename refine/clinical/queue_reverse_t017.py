"""E067 to E074 once, for reverse diagnostics of new acceptances."""
from contextlib import redirect_stdout
from datetime import datetime
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
from .chain_t017 import WRAPPER, confirm
from .queue_strong_t017 import await_trial
from . import study_region_keep_t017 as prev
from .study_reverse_t017 import active, OUT, config, read, save, digest, require_resources
from .check_region_stage_t017 import check as check_source
from .queue_region_t017 import memory_kib, CODE as PREVIOUS_CODE

QUEUE = OUT.parent/'queue1'
CODE = {**PREVIOUS_CODE,
    'queue_region_t017.py': '0ec7f55e518ca91932f934f6deb734030ca2500861f0be0373df132f2d5564ac',
    'check_region_stage_t017.py': '9fdf652934ae67aefbb2dd611cea27d74352cec675e00f5c7bda98523e7417ac',
    'reverse_depth_t017.py': '73b53a28b566e94094baa91d3dbdfa2cd18dbbfca8d04fb396320a2f6a05d511',
    'aligned_depth_t017.py': '27e1fed43e8ac80cc379aac405720cb0547b0004c387043ff5483c03863a1847',
    'study_reverse_t017.py': 'a3e07dcef10ed36e602b448165b15593ff120cbe21d23543877eae16cef5c51a',
    'test_reverse_stage_t017.py': 'd47d50c5464bac7423247fb542c116dd1a675a4c7fbdd57acd61686406370461',
}


def clear_project():
    return (Path.cwd()==Path('/data1/hbcho/biteAssembly/refine/runs/T-017/work') and
            subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip().startswith('51dc3a6455f00d0dccae9030054bea114039ed4f'))


def validate(pid,meta):
    require_resources()
    assert pid>1 and int((prev.OUT/'pid').read_text())==pid
    assert digest(prev.OUT/'manifest.json')==meta and not OUT.exists()
    assert all(digest(Path(__file__).with_name(k))==h for k,h in CODE.items())


def run(pid,meta):
    validate(pid,meta)
    if not clear_project():
        raise SystemExit(76)
    await_trial(prev.OUT,pid,'study_region_keep_t017')
    validate(pid,meta)
    # An exit file can be stale or precede actual wrapper exit.
    if Path(f'/proc/{pid}').exists():
        raise SystemExit(76)
    confirm()
    check_source()
    cfg = config()
    assert cfg['source']==meta and cfg['tags'][0]=='screen'
    if not active():
        print(datetime.now(),'no E067 acceptances',flush=True)
        return
    validate(pid,meta)
    assert cfg==config()
    confirm()
    require_resources()
    if not clear_project() or memory_kib()<=12000000 or os.getloadavg()[0]>=8:
        raise SystemExit(76)
    OUT.mkdir()
    with (OUT/'worker.log').open('x') as log:
        child = subprocess.Popen(['bash','-c',WRAPPER,'t017',str(OUT),sys.executable,
                                  '-Bu','-m','refine.clinical.study_reverse_t017'],
                                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                 start_new_session=True)
    print(datetime.now(),'dispatched',child.pid,flush=True)


def main(pid,meta):
    if not __debug__ or pid<=1 or not re.fullmatch('[0-9a-f]{64}',meta):
        raise SystemExit(77)
    confirm()
    validate(pid,meta)
    if not clear_project():
        raise SystemExit(76)
    os.umask(0o077)
    QUEUE.mkdir()
    rc = 1
    with (QUEUE/'queue.lock').open('x') as lock, (QUEUE/'worker.log').open('x') as log:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (QUEUE/'supervisor.pid').write_text(str(os.getpid()))
        save(QUEUE/'manifest.json',dict(code=CODE,prior=meta,pid=pid,queue=digest(Path(__file__))))
        try:
            with redirect_stdout(log):
                run(pid,meta)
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
    main(int(sys.argv[1]),sys.argv[2])
