import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from bitedata import quality as q


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.base = pd.DataFrame({'split': ['train', 'val', 'test', 'train']},
                                 index=pd.Index(list('abcd'), name='set'))
        self.audit = self.base.assign(gap_min=[.5, .51, .52, .501])

    def test_boundary_and_pairs(self):
        mask = q.groups(self.base, self.audit.iloc[::-1])
        self.assertEqual(mask.tolist(), [False, True, True, True])
        pred = pd.DataFrame({'x': [6., 1.], 'y': [4., 2.], 'lost': [1, 0]}, index=['d', 'a'])
        result = q.report(pred, mask, 'x', 'y', 'lost')
        self.assertEqual(result['gap']['contact_loss_rate'], 1.)
        self.assertEqual(result['gap']['worse_ge1'], 1)
        self.assertEqual(result['clean']['gt5'], 0)
        self.assertEqual(result['all']['n'], 2)

    def test_invalid(self):
        for bad in [self.audit.iloc[1:], self.audit.assign(split='val'),
                    self.audit.assign(gap_min=float('nan')), self.audit.assign(gap_min=-1)]:
            with self.assertRaises(ValueError):
                q.groups(self.base, bad)

    def test_train_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / 'split.csv'
            self.base.to_csv(src)
            with patch.multiple(q, ROOT=root, CLEAN=root / 'split_v1_clean.csv', SPLIT_CSV=str(src),
                                EXPECTED=dict(train=2, val=1, test=1), GAPS=dict(train=1, val=1, test=1)):
                q.build(self.base, self.audit)
                args = Namespace(runs_dir=d, exp_name='run', clean_v1=True, resume=False)
                self.assertEqual(list(q.indexed(q.training_split(args)).index), list('abc'))
                config = root / 'LOG/run/bite_config.json'
                config.parent.mkdir(parents=True)
                config.write_text(json.dumps(dict(flags=vars(args))))
                args.resume = True
                self.assertEqual(q.training_split(args), str(q.CLEAN))
                args.clean_v1 = False
                with self.assertRaises(ValueError):
                    q.training_split(args)
                q.CLEAN.write_text('changed')
                with self.assertRaises(ValueError):
                    q.clean_path()
