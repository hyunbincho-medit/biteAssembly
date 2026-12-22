"""Synthetic terminal state regression, no SSH, no data and no worker calls."""
import fcntl
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from . import preflight_interleave_t017 as p
from .test_recovery_t017 import guard,save,seal


def blocked(fn):
    try:
        fn()
    except (AssertionError, SystemExit):
        return
    raise AssertionError('preflight missed invalid condition')


def run():
    guard()
    with TemporaryDirectory(dir=p.ROOT/'host') as tmp:
        d = Path(tmp)
        save(d/'manifest.json',{})
        h = p.digest(d/'manifest.json')
        params = (99999998,99999999,h,dict(screen=2,repeat=2))
        (d/'pid').write_text(str(params[0]))
        (d/'worker.lock').touch()
        (d/'exit').write_text('0')
        (d/'worker.log').write_text('complete screen False\n')
        save(d/'progress.json',dict(stage='screen',n=4,completed=2,within=2))
        a = d/'screen'
        a.mkdir()
        for i in range(2):
            save(a/f'{i}.json',{})
        seal(a,{},2,False,h)
        seal(d,dict(screen={}),2,False,h)
        assert p.evidence(d,params)['passed'] is False
        with (d/'worker.lock').open('r') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            blocked(lambda:p.evidence(d,params))
        blocked(lambda:p.evidence(d,(params[0],p.os.getpid(),*params[2:])))
        blocked(lambda:p.evidence(d,(params[0]+1,*params[1:])))
        blocked(lambda:p.evidence(d,(*params[:2],'0'*64,params[3])))
        (d/'exit').write_text('75')
        blocked(lambda:p.evidence(d,params))
        (d/'STOP').touch()
        with patch.object(p,'ROOT',d):
            try:
                p.guard()
            except SystemExit as ex:
                assert ex.code==75
            else:
                raise AssertionError('STOP')
        with patch.object(p.time,'time',return_value=1798416000):
            try:
                p.guard()
            except SystemExit as ex:
                assert ex.code==75
            else:
                raise AssertionError('deadline')
    print('terminal rejection, lock, pid, metadata, exit, STOP and deadline checked')


if __name__=='__main__' and __debug__:
    run()
