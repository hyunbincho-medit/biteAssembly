"""Test the E012 completion check on generated, empty set files only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import fcntl
import json
from .test_rank_noise_t017 import guard
from .observe_support_t017 import check,digest,TAGS


def run():
    guard()
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        def save(p,obj):
            p.write_text(json.dumps(obj))
            return digest(p)
        meta = save(d/'manifest.json',dict(synthetic=True))
        (d/'exit').write_text('0')
        (d/'worker.lock').touch()
        (d/'worker.log').write_text(''.join(f'{t} 400 /400\n' for t in TAGS))
        save(d/'progress.json',dict(stage='block3',completed=1600,n=1600,within=400))
        for i,t in enumerate(TAGS):
            guard()
            a = d/t
            a.mkdir()
            for j in range(400):
                (a/f'{100+400*i+j:04}.json').touch()
            h = save(a/'summary.json',dict(n=i))
            save(a/'done.json',dict(n=400,manifest=meta,summary=h))
        root = save(d/'summary.json',dict(n=1200))
        save(d/'done.json',dict(n=1200,pilot=400,manifest=meta,summary=root))
        params = d,meta,root,digest(d/'pilot/done.json')
        assert check(*params)['independent_train']==1200
        def reject():
            try:
                check(*params)
            except (AssertionError,KeyError):
                return
            raise AssertionError('invalid completion accepted')
        with (d/'worker.lock').open() as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            reject()
        for path in ['progress.json','worker.log','block2/done.json','pilot/summary.json',
                     'exit','manifest.json','summary.json','done.json']:
            p = d/path
            old = p.read_bytes()
            p.write_text('{}')
            reject()
            p.write_bytes(old)
        (d/'block3/1699.json').rename(d/'block3/1700.json')
        reject()
        print('E012 complete and 10 mismatches checked')


if __name__=='__main__' and __debug__:
    run()
