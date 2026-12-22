"""Audit E079 with the same stage markers as E074."""
from pathlib import Path
import fcntl
from . import study_bounded_t017 as exp
from .check_reverse_stage_t017 import completed


def check():
    exp.require_resources()
    root = exp.OUT
    pid = int((root/'pid').read_text())
    assert pid>1 and not Path(f'/proc/{pid}').exists()
    with (root/'worker.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH | fcntl.LOCK_NB)
        exp.audit.check()
        assert exp.active()
        cfg,m = exp.config(),exp.digest(root/'manifest.json')
        before = completed(root,cfg,m)
        for tag in cfg['tags']:
            lo = dict(screen=500,repeat=1700)[tag]
            assert exp.stage(root,cfg,m,tag,lo,False)==exp.read(root/tag/'summary.json')
        assert cfg==exp.config() and before==completed(root,cfg,m)
        print('verified',*before,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    check()
