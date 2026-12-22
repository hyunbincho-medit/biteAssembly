"""Test E045 early termination, unavailable repeat, and contradictory markers."""
from pathlib import Path
from tempfile import TemporaryDirectory
from .check_rescore_stage_t017 import exp,completed
from .test_stage_gates_t017 import synthetic_row,expect_blocked,record
from .test_rank_noise_t017 import guard


def test_markers():
    guard()
    rows = [synthetic_row() for _ in range(8)]
    fail = exp.report(rows)
    rows[0]['trials'][2].update(result=record(6,4.),info=dict(action='ranked'))
    success = exp.report(rows)
    for report in (success,fail):
        for layer in report.values():
            layer['pen_up'] = 0
            layer['rescue_lost'] = 0
            layer['vs_base'] = layer['vs_anchor']
    assert exp.passed(dict(keep=success)) and not exp.passed(dict(keep=fail))
    for available,screen,repeat in ((1,False,False),(1,True,False),(2,False,False),
                                    (2,True,False),(2,True,True)):
        guard()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = dict(tags=['screen','repeat'][:available])
            exp.save(root/'manifest.json',cfg)
            meta = exp.digest(root/'manifest.json')
            tags = cfg['tags'] if screen else ['screen']
            scores = {}
            for tag,ok in zip(tags,[screen,repeat]):
                (root/tag).mkdir()
                scores[tag] = dict(keep=success if ok else fail)
                exp.finish(root/tag,meta,1200,scores[tag],ok)
            exp.finish(root,meta,1200*len(tags),scores,ok)
            progress = dict(n=1200*available,completed=1200*len(tags),within=1200,stage=tag)
            exp.save(root/'progress.json',progress)
            (root/'exit').write_text('0')
            (root/'worker.log').write_text(f'complete {tag} {ok}\n')
            def verify():
                return completed(root,cfg,meta)
            assert verify()[0]==tags
            exp.save(root/'progress.json',dict(progress,within=1199))
            expect_blocked(verify)
            exp.save(root/'progress.json',progress)
            (root/'worker.log').write_text('complete missing True')
            expect_blocked(verify)
            (root/'worker.log').write_text(f'complete {tag} {ok}\n')
            exp.save(root/tag/'summary.json',dict(changed=True))
            expect_blocked(verify)


if __name__=='__main__':
    test_markers()
    print('5 completion paths checked on synthetic markers')
