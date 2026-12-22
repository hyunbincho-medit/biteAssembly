"""Synthetic tests for T-017 midpoints, selection, checks and STOP handling."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from . import chain_t017 as queue, host_chain_t017 as host
from .check_polar_t017 import verify_midpoint
from .check_strata_t017 import stats
from .check_updates_t017 import check_scores
from .dense_t017 import accept
from .test_anchor_t017 import rotation


class HandoffTest(unittest.TestCase):
    def test_clock_and_stop(self):
        with TemporaryDirectory() as root, patch.object(host,'BASE',Path(root)), \
                patch.object(host.time,'time',return_value=1798415999) as clock:
            (Path(root)/'host').mkdir()
            self.assertTrue(host.clear())
            clock.return_value=1798416000
            self.assertFalse(host.clear())
            clock.return_value=1798415999
            for name in ('STOP','host/STOP','host/remote.blocked'):
                flag = Path(root)/name
                flag.touch()
                self.assertFalse(host.clear())
                flag.unlink()

    def test_channel(self):
        for line,ready,ok in [('clear\n',True,True),('',True,False),('yes\n',True,False),
                              ('clear\n',False,False)]:
            src = StringIO(line)
            with patch.object(queue.sys,'stdin',src), patch.object(queue,'guard') as guard, \
                    patch.object(queue.sys,'__stdout__',StringIO()) as out, \
                    patch.object(queue.select,'select',return_value=([src] if ready else [],[],[])), \
                    redirect_stdout(StringIO()):
                if ok:
                    queue.confirm()
                    self.assertEqual(guard.call_count,2)
                else:
                    with self.assertRaises(SystemExit) as error:
                        queue.confirm()
                    self.assertEqual(error.exception.code,75)
                self.assertEqual(out.getvalue(),'T017_HOST_STOP_CHECK\n')

    def test_rotation(self):
        a,b,c = rotation(0),rotation(4),rotation(2)
        for k in (1,1+1e-7):
            scale = np.diag([k,1,1,1])
            verify_midpoint(a@scale,b@scale,c)
            for bad in [rotation(2.00001),rotation(-2),np.diag([-1,1,1,1]),
                        c@np.diag([1.0000001,1,1,1])]:
                with self.assertRaises(AssertionError):
                    verify_midpoint(a@scale,b@scale,bad)

    def test_density(self):
        self.assertTrue(accept('relax',100))
        for a,x in [('relax',99.99),('relax',np.nan),('relax',np.inf),('motion',200.)]:
            self.assertFalse(accept(a,x))

    def test_reporting(self):
        a,b = dict(rmse=5.,lost=2),dict(rmse=6.,lost=4)
        self.assertEqual(stats([(b,a,b)]),[6.,6.,1,1,1,1,0,0,0,0,0])
        score = dict(before=dict(mean=5.,median=5.,over5=0),after=dict(mean=6.,median=6.,over5=1),
                     better=0,worse=1,ge05=1,ge1=1,new5=1,rescued5=0,loss_up=1,loss_down=0)
        check_scores([(a,b)],score)
        for field in ('new5','ge1','loss_up'):
            with self.assertRaises(AssertionError):
                check_scores([(a,b)],dict(score,**{field:0}))

    def test_recovery_requires_no_launch(self):
        from . import polar_chain_t017 as retry
        with TemporaryDirectory() as root, patch.object(queue,'QUEUE',Path(root)), \
                patch.object(queue,'confirm'),patch.object(retry,'check_files'):
            for rc,log,ok in [('1','AssertionError',True),('0','AssertionError',False),
                              ('75','AssertionError',False),('1','FileNotFoundError',False),
                              ('1','verified E014\nAssertionError',False),
                              ('1','dispatched\nAssertionError',False)]:
                (Path(root)/'exit').write_text(rc)
                (Path(root)/'worker.log').write_text(log)
                if ok:
                    retry.wait_for_first()
                else:
                    with self.assertRaises(AssertionError):
                        retry.wait_for_first()

    def test_recovery_rejects_missing_progress(self):
        from . import polar_chain_t017 as retry
        import json
        with TemporaryDirectory() as root, patch.object(retry,'wait_for_first'), \
                patch.object(queue,'PRIOR',Path(root)),patch.object(queue,'launch') as launch:
            (Path(root)/'exit').write_text('0')
            (Path(root)/'pid').write_text('6796')
            (Path(root)/'progress.json').write_text(json.dumps(
                dict(completed=2399,n=2400,stage='fresh3',within=399)))
            with self.assertRaises(AssertionError):
                retry.chain()
            launch.assert_not_called()
