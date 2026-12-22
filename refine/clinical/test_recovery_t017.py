"""No SSH, data or worker. Exercise run evidence with a temporary synthetic tree."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import time
from .recovery_t017 import ROOT,check,digest


def guard():
    if not __debug__ or any((ROOT/f).exists() for f in ('STOP','host/STOP')) or time.time()>=1798416000:
        raise SystemExit(75)


def save(p,obj):
    p.write_text(json.dumps(obj))


def seal(d,s,n,ok,meta):
    save(d/'summary.json',s)
    save(d/'done.json',dict(n=n,manifest=meta,summary=digest(d/'summary.json'),passed=ok))


def run():
    guard()
    stages = dict(screen=2,repeat=3)
    for outcomes in [(False,),(True,False),(True,True)]:
        guard()
        with TemporaryDirectory(dir=ROOT/'host') as tmp:
            d = Path(tmp)
            save(d/'manifest.json',dict(workers=1))
            meta = digest(d/'manifest.json')
            summary = {}
            count = 0
            for tag,ok in zip(stages,outcomes):
                stage = d/tag
                stage.mkdir()
                n = stages[tag]
                count += n
                for i in range(n):
                    save(stage/f'{i}.json',{})
                summary[tag] = dict(avg=n)
                seal(stage,summary[tag],n,ok,meta)
            seal(d,summary,count,ok,meta)
            save(d/'progress.json',dict(stage=tag,within=n,completed=count,n=5))
            (d/'worker.log').write_text(f'complete {tag} {ok}\n')
            (d/'exit').write_text('0\n')
            assert check(d,meta,stages)['passed']==ok
            for f in ('manifest.json','progress.json','worker.log','exit','done.json','screen/summary.json',
                      'screen/done.json','summary.json'):
                guard()
                p = d/f
                data = p.read_bytes()
                p.write_text('{}')
                try:
                    check(d,meta,stages)
                except (AssertionError,KeyError):
                    pass
                else:
                    raise AssertionError(f)
                p.write_bytes(data)
            if len(outcomes)==1:
                (d/'repeat').mkdir()
            else:
                (d/'repeat/0.json').unlink()
            try:
                check(d,meta,stages)
            except AssertionError:
                pass
            else:
                raise AssertionError('stage mismatch')
    print('3 terminal paths and 27 mismatches checked')


if __name__=='__main__':
    run()
