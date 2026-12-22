"""Read-only, aggregate-only probe for T-017 on 75. No patient-level outputs."""
from hashlib import sha256
import json
from pathlib import Path
import re
from time import time

BASE = Path('refine/runs/T-017')
LEVELS = ['L0', 'L4', 'L6']


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path, root):
    done = read(path/'done.json')
    if path == root and (root/'exit').read_text().strip() != '0':
        raise ValueError
    if digest(root/'manifest.json') != done['manifest'] or digest(path/'summary.json') != done['summary']:
        raise ValueError
    return done, read(path/'summary.json')


def compact(data, n):
    rows = []
    for k in LEVELS:
        v = data[k]
        p = v['vs_baseline']
        if p['n'] != n:
            raise ValueError
        rows.append(dict(n=n, base=p['before']['mean'], new=p['after']['mean'],
                         base5=p['before']['over5'], new5=p['after']['over5'],
                         severe=v['vs_initial']['ge1'], loss=p.get('loss_up'),
                         gain=p.get('loss_down'), median=p['after']['median']))
    return rows


def snapshot():
    if not BASE.is_dir():
        raise FileNotFoundError
    result = dict(time=int(time()), rows={}, quality=[], issues=[], stages={})
    paths = ['E012/support1', 'E013/gate1', 'E014/anchor1/screen', 'E014/anchor1',
             'E014/quality2', 'E015/recapture1/screen', 'E015/recapture1/repeat',
             'E015/recapture1/holdout']
    for path in sorted(BASE.glob('E[0-9][0-9][0-9]/*/done.json')):
        tag = path.parent.relative_to(BASE).as_posix()
        if tag[:4] >= 'E016' and re.fullmatch(r'E\d{3}/[A-Za-z0-9_-]{1,40}',tag):
            paths.append(tag)
    for tag in paths:
        folder = BASE/tag
        if not (folder/'done.json').exists():
            continue
        root = BASE.joinpath(*tag.split('/')[:2])
        try:
            done, data = load(folder,root)
            n = int(done['n'])
            if tag == 'E014/quality2':
                quality = []
                for group in ('le05','gt05'):
                    b = data[group]
                    if b['n']:
                        level = b['levels']['L4']
                        quality.append([group,b['n'],level['baseline']['mean'],level['e014']['mean']])
                if sum(g[1] for g in quality)!=1200:
                    raise ValueError
                result['quality'] = quality
                continue
            if tag == 'E014/anchor1' and done.get('decision')!='completed':
                continue
            result['rows'][tag] = compact(data,n)
        except (ValueError,KeyError,TypeError,OSError):
            result['issues'].append(tag)
    for d in sorted(BASE.glob('E[0-9][0-9][0-9]/*/progress.json')):
        tag = d.parent.relative_to(BASE).as_posix()
        if tag[:4]<'E014' or not re.fullmatch(r'E\d{3}/[A-Za-z0-9_-]{1,40}',tag):
            continue
        try:
            numbers = read(d)
            marker = d.parent/'exit'
            pidfile = d.parent/'pid'
            if marker.is_file():
                state = 'ended' if marker.read_text().strip()=='0' else 'failed'
            elif pidfile.is_file() and (Path('/proc')/str(int(pidfile.read_text()))/'cwd').resolve()==Path.cwd():
                state = 'stale' if time()-d.stat().st_mtime>900 else 'live'
            else:
                state = 'unknown'
            result['stages'][tag] = [state,int(numbers['completed']),int(numbers['n'])]
        except (ValueError,KeyError,TypeError,OSError):
            continue
    return result


if __name__=='__main__':
    print(json.dumps(snapshot(),allow_nan=False))
