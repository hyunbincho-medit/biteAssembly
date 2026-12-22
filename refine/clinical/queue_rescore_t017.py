"""E041 to E045 once, when the verified screen has E041 acceptances."""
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
from . import study_replicate_t017 as prev
from .study_rescore_t017 import OUT, active, config, check_source, read, save, digest, require_resources
from .queue_replicate_t017 import memory_kib, CODE as PREVIOUS_CODE

QUEUE = OUT.parent/'queue1'
CODE = {**PREVIOUS_CODE,
    'queue_replicate_t017.py': '5db4d19a3ce737e8be1b997d699ef0626e34e4f585b55e4753ab307c0794210e',
    'check_replicate_stage_t017.py': '6acbd8d6dca07a7f86d31568a223966c67b328da09669d9575c10bd537b09355',
    'phase_t017.py': '056f75f605fd82913ce561d4c386a39eb40ac212dca9dae3cbd58b2fc111c1c2',
    'rigid_vote_t017.py': '8596c8db4ad7ffe40e6bcfdefc3c9db97948dcd04c7d359cc46b1ce7776678f0',
    'replace_t017.py': 'a49dedcecf0c3ca9a3e7c469dd4c806a691fd81c5a91137eb019d8a5ea873a4f',
    'rescore_t017.py': '6da5790872f4bf99ad98ad5220d420634fc2a3e558b170b787db17799b4e4a30',
    'study_rescore_t017.py': '86aaf3dab1d251ffa7897080853ae99003ce10e1747e58b35896a678f39d992e',
    'test_rescore_stage_t017.py': '90e4835d5880326e816ebc8a45fbb077bc016889c5bbaba47420ef467116872d',
}


def validate(pid,meta):
    require_resources()
    assert pid>1 and int((prev.OUT/'pid').read_text())==pid
    assert digest(prev.OUT/'manifest.json')==meta and not OUT.exists()
    assert all(digest(Path(__file__).with_name(k))==h for k,h in CODE.items())


def run(pid,meta):
    validate(pid,meta)
    await_trial(prev.OUT,pid,'study_replicate_t017')
    validate(pid,meta)
    # An exit file can be stale or precede actual wrapper exit.
    if Path(f'/proc/{pid}').exists():
        raise SystemExit(76)
    confirm()
    check_source()
    cfg = config()
    assert cfg['source']==meta and cfg['tags'][0]=='screen'
    if not active():
        print(datetime.now(),'no E041 positives',flush=True)
        return
    validate(pid,meta)
    assert cfg==config()
    confirm()
    require_resources()
    if memory_kib()<=12000000 or os.getloadavg()[0]>=8:
        raise SystemExit(76)
    OUT.mkdir()
    with (OUT/'worker.log').open('x') as log:
        child = subprocess.Popen(['bash','-c',WRAPPER,'t017',str(OUT),sys.executable,
                                  '-Bu','-m','refine.clinical.study_rescore_t017'],
                                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                 start_new_session=True)
    print(datetime.now(),'dispatched',child.pid,flush=True)


def main(pid,meta):
    if not __debug__ or pid<=1 or not re.fullmatch('[0-9a-f]{64}',meta):
        raise SystemExit(77)
    confirm()
    validate(pid,meta)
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
