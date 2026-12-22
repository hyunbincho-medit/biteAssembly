"""Read-only independent check of the T-017 frozen train gap strata."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, median
import time

BASE = Path('refine/runs/T-017')
FOLDER = BASE/'E014/quality2'
META = '19252f0cf7827d874ce6718d6e800b754c601810b42e678380023097e48a575a'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify():
    assert (FOLDER/'exit').read_text().strip()=='0'
    done = read(FOLDER/'done.json')
    assert done['n']==1200 and done['manifest']==META==digest(FOLDER/'manifest.json')
    assert done['summary']==digest(FOLDER/'summary.json')
    assert len(list(FOLDER.glob('[0-9][0-9][0-9][0-9].json')))==1200
    assert 'legacy_match 8' in (FOLDER/'worker.log').read_text()
    cfg = read(FOLDER/'manifest.json')
    assert cfg['seed']==0 and cfg['threshold']==.5
    for key,folder in [('source','E012/support1'),('gate','E013/gate1'),('anchor','E014/anchor1/screen')]:
        assert cfg[key]==digest(BASE/folder/'summary.json')
    summary = read(FOLDER/'summary.json')
    bins = {'all':[], 'le05':[], 'gt05':[]}
    for i in range(500,1700):
        if (BASE/'STOP').exists() or time.time()>=1798416000:
            raise SystemExit(75)
        name = f'{i:04}.json'
        row = read(FOLDER/name)
        gap = row['gap']
        assert isfinite(gap) and gap >= 0 and row['floating']==(gap>.5)
        original = read(BASE/'E014/anchor1/screen'/name)
        for j,k in enumerate(('L0','L4','L6')):
            for key,ref in (('e014',original['trials'][j]['result']),
                            ('baseline',original['controls'][j]['baseline']),
                            ('initial',original['controls'][j]['initial'])):
                assert row['trials'][k][key]==[round(ref['rmse'],10),ref['lost']]
        bins['all'].append(row['trials'])
        bins['gt05' if gap>.5 else 'le05'].append(row['trials'])
    for tag,group in bins.items():
        assert len(group)==summary[tag]['n']
        print(tag,len(group))
        if not group:
            continue
        for k in ('L0','L4','L6'):
            for method in ('initial','baseline','e009','e012','e013','e014'):
                stats = summary[tag]['levels'][k][method]
                scores = [r[k][method][0] for r in group]
                assert abs(fmean(scores)-stats['mean'])<1e-10
                assert median(scores)==stats['median'] and sum(x>5 for x in scores)==stats['over5']
                for control in ('initial','baseline'):
                    paired = stats['vs_'+control]
                    delta = [round(r[k][method][0]-r[k][control][0],10) for r in group]
                    assert sum(x>=1 for x in delta)==paired['ge1']
                    assert sum(x>0 for x in delta)==paired['worse']
                    for label,sign in (('loss_up',1),('loss_down',-1)):
                        assert sum(sign*(r[k][method][1]-r[k][control][1])>0 for r in group)==paired[label]
                if method in ('initial','baseline','e014') and len(group)>=5:
                    print(k,method,round(stats['mean'],5),round(stats['median'],5),
                          stats['over5'],stats['vs_initial'],stats['vs_baseline'])
    print('verified',done['summary'])


if __name__=='__main__':
    verify()
