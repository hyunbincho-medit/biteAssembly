"""Read-only E035 recovery preflight, no worker launch and no case output."""
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import io
import json
import os
import re
import subprocess
import sys
import time
from .recovery_t017 import ROOT,JOBS,check,read,digest

BASE = 'E022/moderate1'
EXPECTED = {BASE:(12805,12807,'16928eddbaced0780024f142a03ed4368ad13b71582125a228946837943b7f18',
                  dict(screen=1200,repeat=1200)),**JOBS}
TARGET = ROOT/'E035/interleave1'
RESUME = 'E033/resume1'
EXPECTED[RESUME] = (1142,1145,*EXPECTED.pop('E033/residual1')[2:])


def guard():
    if not __debug__ or (ROOT/'STOP').exists() or time.time()>=1798416000:
        raise SystemExit(75)
    assert Path.cwd()==Path('/data1/hbcho/biteAssembly/refine/runs/T-017/work')
    assert Path(sys.executable).absolute()==Path.cwd()/ROOT/'E001/env/bin/python'
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip().startswith('51dc3a6455f00d0dccae9030054bea114039ed4f')
    assert not os.path.lexists(TARGET)
    memory = next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines()
                  if x.startswith('MemAvailable:'))
    assert memory>12000000 and os.getloadavg()[0]<8


def evidence(folder,params):
    wrapper,worker,meta,stages = params
    assert (folder/'pid').read_text().strip()==str(wrapper)
    assert not any((Path('/proc')/str(pid)).exists() for pid in (wrapper,worker))
    lock = (folder/'worker.lock').stat()
    key = r'\b0*%x:0*%x:%d\b'%(os.major(lock.st_dev),os.minor(lock.st_dev),lock.st_ino)
    assert not re.search(key,Path('/proc/locks').read_text(),re.I)
    result = check(folder,meta,stages)
    # E026 and E029 were already in repeat at loss of connectivity.
    if 'pilot' in stages:
        assert 'repeat' in result['marks']
    return result


def snapshot():
    guard()
    meta = EXPECTED[RESUME][2]
    assert digest(ROOT/'E033/residual1/manifest.json')==meta
    assert read(ROOT/RESUME/'origin.json')==dict(
        source='E033/residual1',manifest=meta,reused=1093,missing=107,worker=1145,
        code='6f68425ff114e077ccf8a514b924bd273f45b761ce5c7d3f05e6b0cfa1e51c13')
    marks = {key:evidence(ROOT/key,params) for key,params in EXPECTED.items()}
    assert marks[BASE]['passed'] and marks[BASE]['summary']=='9f47e530df61ea7c290fb2953233dd4cf0ede20853bb97c5aac8fb2a8ca50fb1'
    return marks


def validate(key,tag):
    from . import check_moderate_t017, check_transfer_t017, check_cache_t017
    from . import check_residual_t017, study_center_t017
    if key=='E029/center1':
        folder = ROOT/key
        assert study_center_t017.OUT==folder
        assert study_center_t017.config()==read(folder/'manifest.json')
        passed = check_cache_t017.audit(folder,EXPECTED[key][2],tag)
        assert passed==read(folder/tag/'done.json')['passed']
    else:
        module = {BASE:check_moderate_t017,'E026/transfer1':check_transfer_t017,
                  RESUME:check_residual_t017}[key]
        if key==RESUME:
            module.OUT = ROOT/key
        assert module.OUT==ROOT/key
        module.audit(tag)


def inspect():
    marks = snapshot()
    from . import study_interleave_t017 as exp, queue_normal_rank_t017 as nxt
    assert exp.OUT==TARGET and exp.PRIOR==ROOT/BASE
    for name,h in nxt.CODE.items():
        assert digest(Path(__file__).with_name(name))==h
    cfg = exp.config()
    assert cfg['workers']==2 and len(cfg['inputs'])==2400
    for key,r in marks.items():
        for tag in r['marks']:
            guard()
            validate(key,tag)
    assert cfg==exp.config() and marks==snapshot()
    return marks


if __name__=='__main__':
    try:
        with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
            results = inspect()
    except Exception as exc:
        print('unconfirmed',type(exc).__name__)
        raise SystemExit(76) from None
    print(json.dumps(results,sort_keys=True))
