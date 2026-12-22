"""E079 mock completion evidence, including a misleading zero exit."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from .check_bounded_stage_t017 import exp,completed
from .test_rank_noise_t017 import guard
from .test_stage_gates_t017 import expect_blocked
from . import host_bounded_t017 as host, check_guarded_relief_t017 as check


def test_complete():
    guard()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = dict(tags=['screen','repeat'])
        exp.save(root/'manifest.json',cfg)
        m = exp.digest(root/'manifest.json')
        (root/'exit').write_text('0')
        def verify():
            return completed(root,cfg,m)
        scores = {}
        for j,tag in enumerate(cfg['tags'],1):
            (root/tag).mkdir()
            scores[tag] = dict(sample=j)
            exp.finish(root/tag,m,1200,scores[tag],True)
            exp.finish(root,m,j*1200,scores,True)
            exp.save(root/'progress.json',dict(stage=tag,n=2400,completed=j*1200,within=1200))
            (root/'worker.log').write_text(f'complete {tag} True\n')
            if j==1:
                expect_blocked(verify)
        assert list(verify()[1])==cfg['tags']
        (root/'worker.log').write_text('complete screen True\n')
        expect_blocked(verify)
        (root/'worker.log').write_text('complete repeat True\n')
        exp.save(root/'repeat/summary.json',{})
        expect_blocked(verify)
    with patch.object(host.subprocess,'Popen') as ssh,patch.object(check,'check',return_value=False):
        try:
            host.run(99999999,'0'*64)
        except SystemExit as exc:
            assert exc.code==76
        else:
            raise AssertionError('unverified E078 accepted')
        assert not ssh.called
    from . import check_bounded_transfer_t017 as transfer
    with patch.object(host.subprocess,'Popen') as ssh,patch.object(check,'check',return_value=True), \
         patch.object(transfer,'check',return_value=False) as gate:
        try:
            host.run(99999999,'0'*64)
        except SystemExit as exc:
            assert exc.code==76
        else:
            raise AssertionError('unverified E080 accepted')
        gate.assert_called_once()
        assert not ssh.called
    print('E079 marker and host gate tests OK')


if __name__=='__main__':
    test_complete()
