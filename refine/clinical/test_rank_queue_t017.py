"""No SSH or process launch. Test handoff gates using artificial stage markers."""
from pathlib import Path
from contextlib import redirect_stdout
import io
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import queue_normal_rank_t017 as q, host_normal_rank_t017 as host
from .test_stage_gates_t017 import expect_blocked


def make_stage(root,screen,final):
    root.mkdir()
    q.save(root/'manifest.json',{'test':True})
    meta = q.digest(root/'manifest.json')
    (root/'pid').write_text('100')
    (root/'exit').write_text('0')
    tags = ['screen','repeat'] if screen else ['screen']
    scores = {}
    for tag in tags:
        (root/tag).mkdir()
        scores[tag] = dict(synthetic=True)
        q.prev.finish(root/tag,meta,1200,scores[tag],screen if tag=='screen' else final)
    n = len(tags)*1200
    q.prev.finish(root,meta,n,scores,final)
    q.save(root/'progress.json',dict(n=2400,completed=n,stage=tags[-1],within=1200))
    return meta


def stopped(fn):
    try:
        fn()
    except SystemExit as error:
        assert error.code==75
    else:
        raise AssertionError('STOP ignored')


def test_queue():
    for screen,final in ((False,False),(True,False),(True,True)):
        with TemporaryDirectory() as tmp:
            current,next_run = Path(tmp)/'prev',Path(tmp)/'next'
            meta = make_stage(current,screen,final)
            cfg = dict(split='a',seed=802,inputs=[],params='b',checked={})
            with patch.object(q.prev,'OUT',current),patch.object(q,'OUT',next_run), \
                 patch.object(q.prev,'config',return_value=cfg),patch.object(q,'config',return_value=cfg), \
                 patch.object(q,'await_trial'),patch.object(q.audit,'verify_stage') as audit, \
                 patch.object(q,'confirm') as confirm,patch.object(q.subprocess,'Popen') as launch, \
                 patch.object(q,'memory_kib',return_value=12000001) as memory, \
                 patch.object(q.os,'getloadavg',return_value=(0.,0.,0.)) as load:
                q.validate(100,meta)
                expect_blocked(lambda:q.validate(101,meta))
                expect_blocked(lambda:q.validate(100,'0'*64))
                confirm.side_effect = SystemExit(75)
                stopped(lambda:q.run(100,meta))
                confirm.side_effect = None
                for free,busy in ((12000000,0.),(12000001,8.)):
                    memory.return_value = free
                    load.return_value = (busy,0.,0.)
                    try:
                        q.run(100,meta)
                    except SystemExit as error:
                        assert error.code==76
                    else:
                        raise AssertionError('resource check')
                assert not next_run.exists() and not launch.called
                load.return_value = (0.,0.,0.)
                audit.reset_mock()
                launch.return_value.pid = 200
                with redirect_stdout(io.StringIO()):
                    q.run(100,meta)
                assert audit.call_count==1+int(screen)
                assert launch.call_count==1
                expect_blocked(lambda:q.run(100,meta))
                assert launch.call_count==1
                (current/'exit').write_text('75')
                expect_blocked(lambda:q.completed_stages(current,meta))
                (current/'exit').write_text('0')
                q.save(current/'progress.json',dict(n=2400,completed=1199))
                expect_blocked(lambda:q.completed_stages(current,meta))
    with patch.object(host.subprocess,'Popen') as ssh,patch.object(host,'clear',return_value=False):
        stopped(lambda:host.run(100,'0'*64))
        assert not ssh.called


if __name__=='__main__':
    test_queue()
    print('synthetic handoff only, no dispatch')
