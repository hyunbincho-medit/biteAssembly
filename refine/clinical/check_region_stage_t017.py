"""Read-only E067 verification. Require the last applicable stage and replay all rows."""
from pathlib import Path
import fcntl
from . import study_region_keep_t017 as exp


def completed(root,cfg,meta,study=exp):
    study.require_resources()
    read = study.read
    assert (root/'exit').read_text().strip()=='0'
    assert meta==study.digest(root/'manifest.json') and cfg==read(root/'manifest.json')
    assert cfg['tags'] in (['screen'],['screen','repeat'])
    study.sealed(root/'screen',1200,meta)
    passed = read(root/'screen/done.json')['passed']
    assert type(passed) is bool
    tags = cfg['tags'] if passed else ['screen']
    assert (root/'repeat').exists()==('repeat' in tags)
    n = len(tags)*1200
    h = study.sealed(root,n,meta)
    assert read(root/'progress.json')==dict(stage=tags[-1],within=1200,completed=n,n=len(cfg['tags'])*1200)
    scores = read(root/'summary.json')
    assert set(scores)==set(tags)
    marks = {}
    for tag in tags:
        marks[tag] = study.sealed(root/tag,1200,meta)
        assert scores[tag]==read(root/tag/'summary.json')
        passed = study.passed(scores[tag])
        assert read(root/tag/'done.json')['passed'] is passed
    assert read(root/'done.json')['passed'] is passed
    with (root/'worker.log').open('rb') as log:
        log.seek(max(0,(root/'worker.log').stat().st_size-1024))
        assert log.read().split()[-3:]==[b'complete',tags[-1].encode(),str(passed).encode()]
    return tags,h,marks


def check():
    exp.require_resources()
    root = exp.OUT
    pid = int((root/'pid').read_text())
    assert pid>1 and not Path(f'/proc/{pid}').exists()
    with (root/'worker.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH | fcntl.LOCK_NB)
        exp.audit.check()
        cfg,meta = exp.config(),exp.digest(root/'manifest.json')
        tags,h,marks = completed(root,cfg,meta)
        for tag in tags:
            lo = dict(screen=500,repeat=1700)[tag]
            assert exp.stage(root,cfg,meta,tag,lo,False)==exp.read(root/tag/'summary.json')
        assert cfg==exp.config() and (tags,h,marks)==completed(root,cfg,meta)
        print('verified',h,marks,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    check()
