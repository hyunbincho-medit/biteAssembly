"""Synthetic E067 handoff test. No SSH, no real child launch."""
from contextlib import redirect_stdout
import fcntl
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import queue_reverse_t017 as q, host_reverse_t017 as host
from .test_stage_gates_t017 import expect_blocked
from .test_replicate_queue_t017 import stopped
from .test_rank_noise_t017 import guard


def test_queue():
    guard()
    pid = 99999999
    with TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
        src,dst = Path(tmp)/'src',Path(tmp)/'dst'
        src.mkdir()
        (src/'pid').write_text(str(pid))
        (src/'worker.log').write_text('complete screen False\n')
        (src/'exit').write_text('0')
        (src/'worker.lock').touch()
        q.save(src/'manifest.json',dict(synthetic=True))
        meta = q.digest(src/'manifest.json')
        cfg = dict(source=meta,tags=['screen'])
        def run():
            q.run(pid,meta)
        with patch.object(q,'clear_project',return_value=True) as project, patch.object(q.prev,'OUT',src),patch.object(q,'OUT',dst), \
             patch.object(q,'check_source') as check,patch.object(q,'config',return_value=cfg), \
             patch.object(q,'confirm') as clear,patch('refine.clinical.queue_strong_t017.confirm'),patch.object(q,'active',return_value=True) as active, \
             patch.object(q.subprocess,'Popen') as launch,patch.object(q,'memory_kib',return_value=12000001) as mem, \
             patch.object(q.os,'getloadavg',return_value=(0.,0.,0.)) as load:
            q.validate(pid,meta)
            expect_blocked(lambda:q.validate(123,meta))
            expect_blocked(lambda:q.validate(pid,'0'*64))
            project.return_value = False
            try:
                run()
            except SystemExit as ex:
                assert ex.code==76
            else:
                raise AssertionError('project')
            project.return_value = True
            clear.side_effect = SystemExit(75)
            stopped(run)
            clear.side_effect = None
            (src/'exit').write_text('75')
            expect_blocked(run)
            (src/'exit').write_text('0')
            with (src/'worker.lock').open('r') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                try:
                    run()
                except BlockingIOError:
                    pass
                else:
                    raise AssertionError('active lock')
            check.side_effect = AssertionError()
            expect_blocked(run)
            check.side_effect = None
            active.return_value = False
            run()
            active.return_value = True
            for free,busy in ((12000000,0.),(12000001,8.)):
                mem.return_value = free
                load.return_value = (busy,0.,0.)
                try:
                    run()
                except SystemExit as ex:
                    assert ex.code==76
                else:
                    raise AssertionError('resource gate')
            assert not dst.exists() and not launch.called
            load.return_value = (0.,0.,0.)
            launch.return_value.pid = 123
            run()
            assert launch.call_args.args[0][-1]=='refine.clinical.study_reverse_t017'
            expect_blocked(run)
            assert launch.call_count==1
    with patch.object(host.subprocess,'Popen') as ssh, patch.object(host,'clear',return_value=False):
        stopped(lambda:host.run(pid,meta))
        assert not ssh.called


if __name__=='__main__':
    test_queue()
    print('E074 mock handoff passed')
