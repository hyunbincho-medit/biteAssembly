"""E045 to E067 once, when the verified screen has E045 keeps."""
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
from . import study_rescore_t017 as prev
from .study_region_keep_t017 import OUT, config, read, save, digest, require_resources
from .check_rescore_stage_t017 import check as check_source
from .queue_rescore_t017 import memory_kib, CODE as PREVIOUS_CODE

QUEUE = OUT.parent/'queue1'
CODE = {**PREVIOUS_CODE,
    'queue_rescore_t017.py': '675c15f4ffac87c002e187d9a5b189ed38946378fdfd69b4b6423b8295744b2f',
    'check_rescore_stage_t017.py': '468b6de4d2907b5d555647cb4850177fb10a89a8dc6a83bd72385d2b9b184c08',
    'open_edge_t017.py': 'd88f703c2770b3a62b066b1bb66ec60143b8b618262017e715c9342e0f29e1fc',
    'rim_t017.py': '5b473652a26be0409f8a3aec2cb927af5d89179222da7b931a5256c1f7d0eaf6',
    'patch_rim_t017.py': '7e6c8c3069d7b81825be4635857a49061dc95c2d3c55e3a6a6047be10f6d4e62',
    'dual_rim_t017.py': '85e5bb3fb22779b808d6d4895573c9dbb569a6bf5053267bd7823c7b0cbbcd78',
    'overlap_t017.py': '1ce56266a115bb60393cd268011ff45d66cba53b0ab522ea6fa7db20e8f7867c',
    'paired_veto_t017.py': '1ce82ae0247e0801d7f728bdab98df62b3681ffe1f0f318a28e79b74a96efa0f',
    'rim_rescue_t017.py': 'fee97a64def68323059254f2a14ab2b3f5936e33bbe1db8a4a8e66e2beb71cc2',
    'spatial_rim_t017.py': '0ab134384c93ad2d28445497a4dabafae72552a8ecb82c18a54890c1d87bb0b1',
    'region_keep_t017.py': '9bdb6170719e5250e605edd9e211f7d991736e444fdc11e7cc120476dd2958f3',
    'study_region_keep_t017.py': '292b6f17a7b1bca5ccf5a19d38701d0b43c8f0bfe33f2c89f19882c669525350',
    'test_region_stage_t017.py': '4848578fc61db8e160984dc39fab17298d9fc4b19c9be6ad4032c675a9cf5cd5',
    'test_region_truth_t017.py': '643aad58a6acff4c18d8e58ff5f5edfc9a6a7c72b01e639a38733f73defb3966',
}


def active():
    return any(s['actions'].get('keep',0) for s in read(prev.OUT/'screen/summary.json')['keep'].values())


def validate(pid,meta):
    require_resources()
    assert pid>1 and int((prev.OUT/'pid').read_text())==pid
    assert digest(prev.OUT/'manifest.json')==meta and not OUT.exists()
    assert all(digest(Path(__file__).with_name(k))==h for k,h in CODE.items())


def run(pid,meta):
    validate(pid,meta)
    await_trial(prev.OUT,pid,'study_rescore_t017')
    validate(pid,meta)
    # An exit file can be stale or precede actual wrapper exit.
    if Path(f'/proc/{pid}').exists():
        raise SystemExit(76)
    confirm()
    check_source()
    cfg = config()
    assert cfg['source']==meta and cfg['tags'][0]=='screen'
    if not active():
        print(datetime.now(),'no E045 keeps',flush=True)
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
                                  '-Bu','-m','refine.clinical.study_region_keep_t017'],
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
