"""One-shot read-only T-017 evidence. No scheduling, lock operations or dispatch."""
from hashlib import sha256
import json
from pathlib import Path
import os
import time

BASE = Path('refine/runs/T-017')
RUNS = ('E012/support1','E026/transfer1','E029/center1','E033/residual1','E033/resume1',
        'E035/interleave1','E036/normal_rank1','E038/mutual1','E041/replicate1','E045/rescore1')
TAGS = ('parity','pilot','block1','block2','block3','screen','repeat')


def digest(p):
    return sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def integer(p):
    if p.is_file():
        s = p.read_text().strip()
        if s.isdecimal() and len(s)<=10:
            return int(s)
    return None


def stage(d,manifest):
    if not (d/'done.json').is_file():
        return 'pending'
    r = json.loads((d/'done.json').read_text())
    h = digest(d/'summary.json')
    if not h or not manifest or r.get('manifest')!=manifest or r.get('summary')!=h:
        return 'unverified'
    return dict(sha256=h,n=r.get('n') if type(r.get('n')) is int else None,
                passed=r.get('passed') if type(r.get('passed')) is bool else None)


def process(pid,folder):
    if pid is None or pid<=1:
        return {}
    p = Path('/proc')/str(pid)
    if not p.exists():
        return dict(pid=pid,live=False)
    if (p/'cwd').resolve()!=Path.cwd():
        return dict(pid=pid,mismatch=True)
    active = (p/'stat').read_text().rsplit(') ',1)[1][0] not in 'ZX'
    result = dict(pid=pid,live=active)
    if active:
        result['lock_held'] = any(f.resolve()==(folder/'worker.lock').resolve() and
            'lock:' in (p/'fdinfo'/f.name).read_text() for f in (p/'fd').iterdir())
    return result


def observe(folder):
    pid = integer(folder/'pid')
    m = digest(folder/'manifest.json')
    z = dict(wrapper=process(pid,folder),manifest=m,exit=integer(folder/'exit'),
             lock_file=(folder/'worker.lock').exists(),root=stage(folder,m))
    if z['wrapper'].get('live'):
        children = Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
        z['children'] = [process(int(k),folder) for k in children]
    for tag in TAGS:
        if (folder/tag).is_dir():
            z[tag] = stage(folder/tag,m)
    progress = folder/'progress.json'
    if progress.is_file():
        r = json.loads(progress.read_text())
        z['progress'] = {k:r[k] for k in ('n','within','completed') if type(r.get(k)) is int}
        if r.get('stage') in TAGS:
            z['progress']['stage'] = r['stage']
    log = folder/'worker.log'
    if log.is_file():
        with log.open('rb') as f:
            f.seek(max(0,log.stat().st_size-1024))
            words = f.read().decode(errors='ignore').strip().splitlines()
        z['log_mtime'] = int(log.stat().st_mtime)
        last = words[-1].split() if words else []
        z['log_complete'] = len(last)>=3 and last[-3]=='complete' and last[-2] in TAGS
        if z['log_complete']:
            z['last_stage'] = last[-2]
    return z


def run():
    if Path.cwd()!=Path('/data1/hbcho/biteAssembly/refine/runs/T-017/work') or not BASE.is_dir():
        raise SystemExit(77)
    mem = next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines()
               if x.startswith('MemAvailable:'))
    print(json.dumps(dict(stop=(BASE/'STOP').exists(),expired=time.time()>=1798416000,
                          mem_kib=mem,load=os.getloadavg()[0])))
    for name in RUNS:
        try:
            d = BASE/name
            print(name,json.dumps(observe(d) if d.is_dir() else None))
        except Exception as exc:
            print(name,'UNKNOWN',type(exc).__name__)


if __name__=='__main__':
    run()
