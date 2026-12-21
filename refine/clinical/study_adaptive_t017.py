"""T-017 E011: replay a geometry-conditioned motion guard on fixed train outputs."""
import fcntl, json, os, time
from pathlib import Path
from .pilot import ROOT, digest, save
from .study_release import stop
from .batch import available
from .study_motion import report

SOURCE = ROOT / 'E010/motion400'
OUT = ROOT / 'E011/adaptive400'


def main():
    if stop() or not available():
        raise SystemExit(75)
    done = json.loads((SOURCE/'done.json').read_text())
    assert (SOURCE/'exit').read_text().strip() == '0'
    assert done['n'] == 400 and digest(SOURCE/'manifest.json') == done['manifest']
    assert digest(SOURCE/'summary.json') == done['summary']
    OUT.mkdir(parents=True, exist_ok=False)
    cfg = {'source_manifest':done['manifest'], 'source_summary':done['summary'],
           'source_done':digest(SOURCE/'done.json'), 'code':digest(Path(__file__)),
           'indices':[100,500], 'valid_min':100, 'negative_rms_max_mm':0.23,
           'rule':'apply E010 fallback only when initial geometry is valid and not severely penetrating',
           'split':'train', 'test_uses':0}
    save(OUT/'manifest.json',cfg)
    for count,i in enumerate(range(100,500),1):
        if stop() or not available():
            raise SystemExit(75)
        row = json.loads((SOURCE/f'{i:04}.json').read_text())
        ref = json.loads((SOURCE/'reference'/f'{i:04}.json').read_text())
        for trial,reference in zip(row['trials'],ref['trials'],strict=True):
            first = reference['info'].get('first', {})
            reliable = first.get('valid',0)>=100 and first.get('neg_rms',float('inf'))<=0.23
            if trial['info']['fallback'] and not reliable:
                trial['result'] = trial['retain']
                trial['info']['fallback'] = False
        save(OUT/f'{i:04}.json',row)
        save(OUT/'progress.json',{'completed':count,'n':400})
        print('completed',count,'/ 400',flush=True)
    report(OUT,range(100,500))
    save(OUT/'done.json',{'n':400,'manifest':digest(OUT/'manifest.json'),
                           'summary':digest(OUT/'summary.json')})

if __name__ == '__main__':
    p=ROOT/'E011'
    p.mkdir(parents=True,exist_ok=True)
    with (p/'adaptive.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
