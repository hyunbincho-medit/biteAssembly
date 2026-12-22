"""Read-only E041 completion check. A passed screen alone cannot prove repeat."""
from . import study_replicate_t017 as exp
from .check_strata_t017 import sealed


def completed(root,cfg,meta):
    exp.require_resources()
    assert (root/'exit').read_text().strip()=='0'
    assert exp.digest(root/'manifest.json')==meta and cfg==exp.read(root/'manifest.json')
    assert cfg['tags'] in (['screen'],['screen','repeat'])
    sealed(root/'screen',1200,meta)
    ok = exp.read(root/'screen/done.json')['passed']
    assert type(ok) is bool
    tags = cfg['tags'] if ok else ['screen']
    assert (root/'repeat').exists()==('repeat' in tags)
    n = 1200*len(tags)
    h = sealed(root,n,meta)
    assert exp.read(root/'progress.json')==dict(n=1200*len(cfg['tags']),completed=n,
                                              within=1200,stage=tags[-1])
    scores = exp.read(root/'summary.json')
    assert set(scores)==set(tags)
    marks = {}
    for tag in tags:
        marks[tag] = sealed(root/tag,1200,meta)
        assert scores[tag]==exp.read(root/tag/'summary.json')
        ok = exp.passed(scores[tag])
        assert exp.read(root/tag/'done.json')['passed'] is ok
    assert exp.read(root/'done.json')['passed'] is ok
    last = (root/'worker.log').read_text().splitlines()[-1].split()
    assert last[-3:]==['complete',tags[-1],str(ok)]
    return tags,h,marks


def check():
    import fcntl
    from pathlib import Path
    from .check_mutual_t017 import verify_stage
    root = exp.OUT
    cfg,meta = exp.config(),exp.digest(root/'manifest.json')
    pid = int((root/'pid').read_text())
    assert pid>1 and not Path(f'/proc/{pid}').exists()
    with (root/'worker.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH | fcntl.LOCK_NB)
        tags,h,marks = completed(root,cfg,meta)
        for tag in tags:
            lo = dict(screen=500,repeat=1700)[tag]
            verify_stage(exp.SOURCE,exp.base.PRIOR,exp.base.config(),cfg['source'],tag,lo)
            exp.audit(root,cfg,meta,tag,lo)
        assert (tags,h,marks)==completed(root,cfg,meta)
        print('verified',h,marks,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    check()
