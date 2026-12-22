"""One E036 -> E038 handoff after normal termination, even on a scientific rejection."""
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
from . import study_normal_rank_t017 as prev, check_normal_rank_t017 as audit
from .study_mutual_t017 import OUT, PRIOR, config, read, save, digest, require_resources
from .queue_normal_rank_t017 import completed_stages, memory_kib, CODE as PREVIOUS_CODE

QUEUE = OUT.parent/'queue1'
CODE = {**PREVIOUS_CODE,
    'queue_normal_rank_t017.py': '4a3abba3f2ff3c7537fdeb1b544a2f663f472877d993b6e57fdeed3e846547df',
    'mutual_t017.py': '2fe9824339b07fc35bab9858963a5c63df0c14c0eca75af067b5c8fceb3d72b1',
    'study_mutual_t017.py': '26ff1391386a3198f4572b40f25440c097ea6aa2e778fa9075bb2f96ba989f10',
    'check_mutual_t017.py': 'd71e1a605cf827d7a7bfc4b9076b719e9d28ac98af8803e2b62ada2dfa1df81c',
    'test_mutual_t017.py': 'f200e45d299aba4a4a2e6a3335b89185bd64fbcc4adab275f1bf7e16b3d6f750',
    'test_mutual_stage_t017.py': '71de59e317a6e6cc89ddde1e41ed83fc714c47dbeb62635c8c3488aae3fd0368',
    'moderate_t017.py': '8f22feb925d639012e095f363696cbe445183c2ab4d73b94fb1053d179536279',
    'study_motion.py': '734b0a3dbb53074f8b07e8ad7fe16d9fe3094003365ca42d0fd846cff88e3b9d',
    'study_release.py': 'e0a9018e0f02a26a8d64ed13a905f1a909aeefc61701ac9d77539eb0c738f0c8',
    'batch.py': '246db3edee1ad0dc69bb7abd1dbc4304e7f2052233e91beab475c79a156739c9',
}


def validate(pid,meta):
    require_resources()
    assert pid>1 and int((prev.OUT/'pid').read_text())==pid
    assert digest(prev.OUT/'manifest.json')==meta and not OUT.exists()
    assert all(digest(Path(__file__).with_name(k))==h for k,h in CODE.items())


def run(pid,meta):
    validate(pid,meta)
    await_trial(prev.OUT,pid,'study_normal_rank_t017')
    validate(pid,meta)
    # An exit file can be stale or precede actual wrapper exit.
    if Path(f'/proc/{pid}').exists():
        raise SystemExit(76)
    tags = completed_stages(prev.OUT,meta)
    last = (prev.OUT/'worker.log').read_text().splitlines()[-1].split()
    passed = read(prev.OUT/'done.json')['passed']
    assert last[-3:]==['complete',tags[-1],str(passed)]
    cfg = prev.config()
    for tag in tags:
        confirm()
        audit.verify_stage(prev.OUT,PRIOR,cfg,meta,tag,dict(screen=500,repeat=1700)[tag])
    next_cfg = config()
    for k in ('split','inputs','seed','params','checked'):
        assert next_cfg[k]==cfg[k]
    validate(pid,meta)
    assert completed_stages(prev.OUT,meta)==tags
    confirm()
    require_resources()
    if memory_kib()<=12000000 or os.getloadavg()[0]>=8:
        raise SystemExit(76)
    OUT.mkdir()
    with (OUT/'worker.log').open('x') as log:
        child = subprocess.Popen(['bash','-c',WRAPPER,'t017',str(OUT),sys.executable,
                                  '-Bu','-m','refine.clinical.study_mutual_t017'],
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
