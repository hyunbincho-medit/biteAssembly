"""One E038 -> E041 handoff after normal termination, with ranked screen cases."""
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
from . import study_mutual_t017 as prev, check_mutual_t017 as audit
from .study_replicate_t017 import OUT, active_screen, config, read, save, digest, require_resources
from .queue_mutual_t017 import completed_stages, memory_kib, CODE as PREVIOUS_CODE

QUEUE = OUT.parent/'queue1'
CODE = {**PREVIOUS_CODE,
    'queue_mutual_t017.py': '8c433380dedfca323e889b3b843b21fada028cb9c3a72417a10eadd0dcd4e24d',
    'replicate_t017.py': '2eb031e7958d101bd73805c21c86b51ab4a23960a1a15e545d031095c97afbd6',
    'study_replicate_t017.py': '8420f5b2b5f9961709c0bef9d6e968a54a4cb41dc5062181eb1b03a2aba14d73',
    'stable_face_t017.py': 'f666a2e645224e7958c6caa98b0c29b468bdc45e7d98facea3bc4ab77069de53',
    'prior_vote_t017.py': '3d982558bdcff3c7f5159ef1b08e7085d4be364b80f94d5cf313398203204a0a',
    'area_vote_t017.py': '4aa60a714f209660cc637524b56a4774762590d19026faff5faee2cbed5fec05',
    'center_surface_t017.py': '473bbc934b86321012ed97901be043e62c0451dea359840a2ab4891b1c80af0f',
    'test_replicate_stage_t017.py': '3c0ac7898f59792a345bbaffbcf3c76280781344fc1358fac915ac9d3108adfd',
}


def validate(pid,meta):
    require_resources()
    assert pid>1 and int((prev.OUT/'pid').read_text())==pid
    assert digest(prev.OUT/'manifest.json')==meta and not OUT.exists()
    assert all(digest(Path(__file__).with_name(k))==h for k,h in CODE.items())


def run(pid,meta):
    validate(pid,meta)
    await_trial(prev.OUT,pid,'study_mutual_t017')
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
        audit.verify_stage(prev.OUT,prev.PRIOR,cfg,meta,tag,dict(screen=500,repeat=1700)[tag])
    if not active_screen():
        print(datetime.now(),'no ranked screen cases',flush=True)
        return
    next_cfg = config()
    assert next_cfg['source']==meta and next_cfg['tags']==tags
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
                                  '-Bu','-m','refine.clinical.study_replicate_t017'],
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
