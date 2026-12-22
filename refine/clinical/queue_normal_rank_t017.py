"""One E035 -> E036 handoff after normal termination, even on a scientific rejection."""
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
from . import study_interleave_t017 as prev, check_interleave_t017 as audit
from .study_normal_rank_t017 import OUT, PRIOR, config, read, save, digest, require_resources
from .check_strata_t017 import sealed

QUEUE = OUT.parent/'queue1'
CODE = {
    'chain_t017.py': '26ccfadba8125e6a5a7a45a9c292681ccd83f417f07a0e6c17b9addee9b8682d',
    'queue_strong_t017.py': '548eb58db41a80c7f374dc0257551f8de85837eee643542e3307fb98a745fdba',
    'study_interleave_t017.py': '1c569d4588156a18d528921bb0e0e586683313c4a3fc77787c256173f9249d14',
    'interleave_t017.py': '2e45829a1408bdc14777068015cff224b2cefb0c69ae4faf39b5ebdbe6845ded',
    'check_interleave_t017.py': '76a36ad474931ffd09ed7c69e5a34968ae825ce7597d4e79255cc268059ba8d3',
    'normal_rank_t017.py': '6ebb3b222e2e9368168dae67b21b88baf8627b0faf6857568041162cb6de7036',
    'study_normal_rank_t017.py': 'f73a80a60c58ecc2a12677309a5a1bae0ae8de2d41e1724c18f08097f98e524b',
    'check_normal_rank_t017.py': '0d7d5391d7df2719ff810234a5a8379a0af5206f0ad7affedc0acadf476a473a',
    'test_normal_rank_t017.py': '2a98ff6333c3f59f7066d9f033944c748d71e6e97a46222537da4c7fd61bb20c',
    'check_residual_t017.py': '3b1ac48d6832c0b20736c3d9baaac3e9e86a7c40513ffef654e61a32bfbfe8e2',
    'check_route_t017.py': '591a67491c47b363b8f5d4efdcb2e5ee4f003d805539995a9d848e47588fb731',
    'check_replica_t017.py': '0405c1a91575bbc9cf51de71e526f40c72818954c6c5c4ead6ef6b9892adfa1e',
    'check_strata_t017.py': 'cb1e80dea2f518cfc0b3b3b5e8e1d98c262d1f7a18d8ff9c048b6e8423168b1e',
    'check_trials_t017.py': '9025cc1a5571e628740d61ee8f4000f7682e05e9ab0c56ae8c8cf8ef41ceb0ee',
    'study_moderate_t017.py': '7a2b44f1223a697f75fa1b17a26643bc4f18d00253cefc7c48c175d818bece19',
    'study_sparse_release_t017.py': '1b49d98ce632ea000b3a11421e662cc7f072872514836f97a5de29ae90db5e7c',
    'study_transfer_t017.py': 'f6c8e36f536a15f74dbdcdbd6223c4aab1063e6faf49c3d4a87a24889f48f6b6',
    'study_tangent_t017.py': 'adadec34b6176d82a8c9f0e542a79dbc7153bddfa8d6f298d18346d63068793a',
    'band_tree_t017.py': '9ae7f21a8877d84af6d899906857c211455f5ecc40676ffe8d1717d004b704cd',
}


def validate(pid,meta):
    require_resources()
    assert pid>1 and int((prev.OUT/'pid').read_text())==pid
    assert digest(prev.OUT/'manifest.json')==meta and not OUT.exists()
    assert all(digest(Path(__file__).with_name(k))==h for k,h in CODE.items())


def completed_stages(root,meta):
    assert (root/'exit').read_text().strip()=='0'
    sealed(root/'screen',1200,meta)
    screen = read(root/'screen/done.json')['passed']
    assert type(screen) is bool
    tags = ['screen','repeat'] if screen else ['screen']
    n = 1200*len(tags)
    sealed(root,n,meta)
    assert read(root/'progress.json')==dict(n=2400,completed=n,within=1200,stage=tags[-1])
    assert set(read(root/'summary.json'))==set(tags)
    assert (root/'repeat').exists()==screen
    for tag in tags:
        sealed(root/tag,1200,meta)
        assert read(root/tag/'summary.json')==read(root/'summary.json')[tag]
    passed = read(root/tags[-1]/'done.json')['passed']
    assert type(passed) is bool and read(root/'done.json')['passed']==passed
    return tags


def memory_kib():
    fields = Path('/proc/meminfo').read_text().splitlines()
    return int(next(x.split()[1] for x in fields if x.startswith('MemAvailable:')))


def run(pid,meta):
    validate(pid,meta)
    await_trial(prev.OUT,pid,'study_interleave_t017')
    validate(pid,meta)
    tags = completed_stages(prev.OUT,meta)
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
                                  '-Bu','-m','refine.clinical.study_normal_rank_t017'],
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
