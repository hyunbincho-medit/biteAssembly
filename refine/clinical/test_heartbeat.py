"""Check scheduling without accessing the network or launching a research session."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from . import heartbeat as hb


class HeartbeatTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.host = Path(tmp.name)/'host'
        self.host.mkdir()
        self.log = self.host/'events.log'
        self.log.write_text('20261221-110000 hourly started\n')
        self.status = dict(stop=False,now=2000,jobs=[],completed=2,failures=0)

    def check(self, hour=11, minute=10, day=21, dry=False, start=False, busy=False, audit=False):
        with patch.object(hb,'HOST',self.host), patch.object(hb,'datetime') as clock, \
                patch.object(hb,'probe',return_value=self.status) as probe, \
                patch.object(hb,'busy',return_value=busy), patch.object(hb.subprocess,'run') as run:
            clock.now.return_value = datetime(2026,12,day,hour,minute,tzinfo=hb.KST)
            clock.strptime.side_effect = datetime.strptime
            run.return_value.returncode = 0
            result = hb.check(dry,audit)
            self.assertEqual(run.call_count,int(start))
            if start:
                run.assert_called_once_with(['systemctl','--user','start','--no-block',
                                             't017-research.service'],capture_output=True,timeout=15)
            if not probe.called:
                self.assertEqual(result['state'],'stopped')
            return result['state']

    def test_next_tick_and_backoff(self):
        self.assertEqual(self.check(),'idle')
        self.assertEqual(self.check(12,0,start=True),'idle')
        self.assertEqual(self.check(12,dry=True),'idle')
        self.assertEqual(self.check(12,start=True),'idle')
        self.log.write_text('20261221-121000 hourly started id=x\n20261221-121010 hourly exit=1 id=x\n')
        self.assertEqual(self.check(12,11),'idle')
        self.assertEqual(self.check(12,20),'idle')
        with self.log.open('a') as log:
            log.write('20261221-122000 hourly started id=y\n20261221-122010 hourly exit=1 id=y\n')
        self.assertEqual(self.check(12,30),'idle')
        self.assertEqual(self.check(13,10),'idle')
        self.assertEqual(self.check(13,20,start=True),'idle')

    def test_empty_queue_after_clean_exit(self):
        self.log.write_text('20261221-130000 hourly started id=x\n20261221-130218 hourly exit=0 id=x\n')
        self.status['success'] = datetime(2026,12,21,13,1,31,tzinfo=hb.KST).timestamp()
        self.assertEqual(self.check(13,2),'idle')
        self.assertEqual(self.check(13,10,start=True),'idle')
        self.assertEqual(self.check(13,10,busy=True),'researching')
        (self.host/'remote.blocked').touch()
        self.assertEqual(self.check(13,20),'idle')
        self.assertEqual(self.check(13,30),'idle')

    def test_delayed_agent_and_duplicates(self):
        self.log.write_text('20261221-134001 hourly started id=z\n20261221-134459 hourly exit=0 id=z\n')
        self.assertEqual(self.check(13,49),'idle')
        self.assertEqual(self.check(13,50),'idle')
        self.assertEqual(self.check(14,0),'idle')
        self.assertEqual(self.check(14,10),'idle')


    def test_running_and_missing(self):
        self.assertEqual(self.check(12,busy=True),'researching')
        self.status['jobs'] = [dict(live=True,updated=1600)]
        self.assertEqual(self.check(12),'running')
        self.status['jobs'][0]['updated'] = 1100
        self.assertEqual(self.check(12,start=True),'stalled')
        self.status['jobs'][0]['live'] = False
        self.assertEqual(self.check(12,start=True),'missing_exit')
        self.status.clear()
        self.assertEqual(self.check(12),'unknown')

    def test_stop(self):
        self.assertEqual(self.check(9,0,28),'stopped')
        self.status['stop'] = True
        self.assertEqual(self.check(12),'stopped')
        self.status['stop'] = False
        (self.host/'STOP').touch()
        self.assertEqual(self.check(12),'stopped')

    def test_outcome_is_independent_of_agent_exit(self):
        history = '20261221-120000 hourly started id=abc\n'
        with patch.object(hb,'HOST',self.host):
            self.assertEqual(hb.outcome(self.status,'idle',history),'session_failed')
            history += '20261221-120200 hourly exit=0 id=abc\n'
            self.assertEqual(hb.outcome(self.status,'idle',history),'no_experiment')
            self.assertEqual(hb.outcome(self.status,'running',history),'running')
            self.status['success'] = datetime(2026,12,21,12,1,tzinfo=hb.KST).timestamp()
            self.assertEqual(hb.outcome(self.status,'idle',history),'completed_waiting')
            self.status['failure'] = self.status['success'] + 1
            self.assertEqual(hb.outcome(self.status,'idle',history),'experiment_failed')
            (self.host/'remote.blocked').touch()
            self.assertEqual(hb.outcome(self.status,'idle',history),'approval_blocked')
            hb.save_event(dict(outcome='completed_waiting'))
            self.assertEqual((self.host/'latest.json').read_text(),
                             (self.host/'heartbeat.jsonl').read_text())

    def test_audit_never_requests_a_second_session(self):
        self.log.write_text('20261221-130000 hourly started id=a\n20261221-132100 hourly exit=0 id=a\n')
        self.assertEqual(self.check(13,21,audit=True),'idle')
        self.assertEqual(self.check(14,0,start=True),'idle')
        self.assertEqual(self.check(13,30,audit=True),'idle')

    def test_failed_probe_does_not_trigger_research(self):
        with patch.object(hb,'HOST',self.host), patch.object(hb,'datetime') as clock, \
                patch.object(hb,'probe',side_effect=OSError), patch.object(hb.subprocess,'run') as run:
            clock.now.return_value = datetime(2026,12,21,13,10,tzinfo=hb.KST)
            event = hb.check()
            self.assertTrue(event['alert'])
            self.assertEqual(event['state'],'unknown')
            run.assert_not_called()

    def test_handoff_and_normal_work_skip_model_even_on_hour(self):
        self.status.update(queues=['E038/queue1'],last=1970)
        self.assertEqual(self.check(12,0),'handoff')
        self.status['jobs']=[dict(live=True,updated=1999)]
        self.assertEqual(self.check(12,0),'running')
        self.assertEqual(self.check(7,0,day=22),'running')

    def test_event_backoff_and_new_completion(self):
        self.log.write_text('20261221-115900 event started id=x\n20261221-120100 event exit=0 id=x\n')
        self.assertEqual(self.check(12,10),'idle')
        self.status['success']=datetime(2026,12,21,12,5,tzinfo=hb.KST).timestamp()
        self.assertEqual(self.check(12,10,start=True),'idle')
        self.assertEqual(self.check(12,10,busy=True),'researching')

    def test_network_recovery_after_three_ticks_only(self):
        with patch.object(hb,'HOST',self.host), patch.object(hb,'datetime') as clock,                 patch.object(hb,'probe',side_effect=OSError), patch.object(hb.subprocess,'run') as run:
            clock.strptime.side_effect = datetime.strptime
            run.return_value.returncode=0
            for idx,minute in enumerate((0,10,20),1):
                clock.now.return_value=datetime(2026,12,21,13,minute,tzinfo=hb.KST)
                self.assertEqual(hb.check()['consecutive_failures'],idx)
                self.assertEqual(hb.check(audit=True)['consecutive_failures'],idx)
                self.assertEqual(run.call_count,int(idx==3))
            self.assertTrue(hb.check(permit=True)['permitted'])
            self.assertEqual(run.call_count,1)

    def test_service_recheck_under_lock(self):
        with patch.object(hb,'HOST',self.host),patch.object(hb,'datetime') as clock,                 patch.object(hb,'probe',return_value=self.status),patch.object(hb.subprocess,'run') as run:
            clock.now.return_value=datetime(2026,12,21,13,0,tzinfo=hb.KST)
            clock.strptime.side_effect=datetime.strptime
            self.assertTrue(hb.check(permit=True)['permitted'])
            self.status['jobs']=[dict(live=True,updated=1980)]
            self.assertFalse(hb.check(permit=True).get('permitted'))
            run.assert_not_called()
