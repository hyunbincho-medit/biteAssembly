"""Verify E074 diagnostics independently of the wrapper exit and the screen score."""
from pathlib import Path
import fcntl
from . import study_reverse_t017 as exp


def completed(root,cfg,m):
    exp.require_resources()
    assert (root/'exit').read_text().strip()=='0'
    assert exp.digest(root/'manifest.json')==m and exp.read(root/'manifest.json')==cfg
    tags = cfg['tags']
    assert tags in (['screen'],['screen','repeat'])
    assert (root/'repeat').exists()==('repeat' in tags)
    n = len(tags)*1200
    assert exp.read(root/'progress.json')==dict(stage=tags[-1],within=1200,n=n,completed=n)
    summary = exp.sealed(root,n,m)
    assert exp.read(root/'done.json')['passed'] is True
    scores = exp.read(root/'summary.json')
    assert set(scores)==set(tags)
    marks = {}
    for tag in tags:
        marks[tag] = exp.sealed(root/tag,1200,m)
        assert exp.read(root/tag/'done.json')['passed'] is True
        assert scores[tag]==exp.read(root/tag/'summary.json')
    with (root/'worker.log').open('rb') as log:
        log.seek(max(0,(root/'worker.log').stat().st_size-1024))
        assert log.read().split()[-3:]==[b'complete',tags[-1].encode(),b'True']
    return summary,marks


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
