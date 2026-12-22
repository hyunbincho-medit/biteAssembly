"""Offline tests for one local report per KST date and safe fallback."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from . import daily_t017 as day


class DailyTest(TestCase):
    def setUp(self):
        directory=TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root=Path(directory.name)
        self.host=self.root/'host'
        self.host.mkdir()
        self.data=dict(time=1797900000,results=[],jobs=[],queues=[],issues=[])
        self.out=self.root/'REPORT_2026-12-23_0700.html'

    def run_at(self,hour,number=23,failed=False):
        with patch.multiple(day,HOST=self.host,CACHE=self.host/'cache',DEST=self.root), \
                patch.object(day,'datetime',wraps=datetime) as clock, \
                patch.object(day,'collect',return_value=self.data,side_effect=OSError if failed else None) as collect:
            clock.now.return_value=datetime(2026,12,number,hour,tzinfo=day.KST)
            day.main()
            return collect.call_count

    def test_once_per_day(self):
        self.assertEqual(self.run_at(6),0)
        self.assertEqual(self.run_at(7),1)
        self.assertIn('2026-12-23',self.out.read_text())
        self.assertEqual(self.run_at(7),0)
        self.assertEqual(self.run_at(7,24),1)
        self.assertEqual(len(list(self.root.glob('*.html'))),2)
        self.assertEqual(self.run_at(7,28),1)
        self.assertEqual(self.run_at(9,28),0)
        self.assertEqual(self.run_at(7,29),0)

    def test_offline_and_stop(self):
        self.run_at(7,failed=True)
        self.assertIn('조회에 실패',self.out.read_text())
        (self.host/'STOP').touch()
        self.assertEqual(self.run_at(7,24),0)

    def test_cached_report_labels_stale_data(self):
        self.run_at(7)
        self.run_at(7,24,True)
        report=(self.root/'REPORT_2026-12-24_0700.html').read_text()
        self.assertIn('마지막으로 저장한',report)
        self.assertNotIn('@@',report)
