"""Single-use E074 to E079 handoff after full audit."""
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
from . import study_reverse_t017 as prev
from .study_bounded_t017 import active, OUT, config, read, save, digest, require_resources
from .check_reverse_stage_t017 import check as check_source
from .queue_reverse_t017 import memory_kib, CODE as PREVIOUS_CODE

QUEUE = OUT.parent/'queue1'
CODE = {**PREVIOUS_CODE,
    'queue_reverse_t017.py': '55bfabcb40973fcc9f140e479bb46103d2b2de750ad6691291246e955af1cc92',
    'check_reverse_stage_t017.py': '619878f38e6d75f2500af6fb5671ea5ca7ec1db9e61ad5880fad523a74d0d659',
    'relieve_t017.py': '334cb2cf597c33b443732523e54bc3b95971291f8f2a5c2f0f871335075c5481',
    'contact_relief_t017.py': '8718a22cf91807ceff7852f37227ea391aa597d2800f79ab1a412f3c945e7118',
    'guarded_relief_t017.py': 'a9831ee520b68f36e3855a27267dbff4c5e46ce9ab8f3bae87611eafda4eed50',
    'study_bounded_t017.py': 'e7038a4b0f2340a12cbb2828f942b7b30ff8e3582966be91ca943aedbb79e5e3',
    'test_bounded_stage_t017.py': '8470e69a889820cc9cfe1b524dc7ea14ee2527cc3d386e2764c073851fbd142f',
    'check_bounded_stage_t017.py': '3a12b7b3d8b111e6fca0d66278f615dda08d1ce46437826ac1e38b5ffd533e79',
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
    await_trial(prev.OUT,pid,'study_reverse_t017')
    validate(pid,meta)
    # An exit file can be stale or precede actual wrapper exit.
    if Path(f'/proc/{pid}').exists():
        raise SystemExit(76)
    confirm()
    check_source()
    cfg = config()
    assert cfg['source']==meta and cfg['tags'][0]=='screen'
    if not active():
        print(datetime.now(),'no E074 single warnings',flush=True)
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
                                  '-Bu','-m','refine.clinical.study_bounded_t017'],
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
