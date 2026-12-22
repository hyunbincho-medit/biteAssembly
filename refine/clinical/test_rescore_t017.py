"""Replay synthetic E045 positives through the post-E041 adapter."""
from collections import Counter
import json
from unittest.mock import patch
from . import test_distort_t017 as panel
from .rescore_t017 import predict
from .check_distort_t017 import verify


def run():
    panel.guard()
    assert verify()
    counts = Counter()
    for d in sorted(p for p in panel.OUT.iterdir() if p.is_dir()):
        panel.guard()
        period,flip,amp = d.name.split('-')
        data = panel.fixture(float(period),int(flip),float(amp))
        for path in d.glob('*.json'):
            row = json.loads(path.read_text())
            if row.get('action') not in ('keep','replace','rollback'):
                continue
            def adapter(mesh,initial,upper,lower,i,prior,pose,guard):
                result,info = predict(mesh,initial,upper,lower,i,prior,pose,guard,seed=4503)
                assert info.pop('extra')==row['vote']['extra']
                return result,dict(**info,vote=row['vote'])
            with patch.object(panel,'evaluate',side_effect=adapter) as actual:
                replay = panel.trial(data,int(path.stem))
                assert actual.call_count==1 and replay==row
            counts[row['action']]+=1
    print('adapter matched',counts)


if __name__=='__main__':
    run()
