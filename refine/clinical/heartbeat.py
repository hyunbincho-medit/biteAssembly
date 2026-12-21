"""Host-only T-017 liveness check. Emit aggregates, never case paths or SSH output."""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
import re
from pathlib import Path
import subprocess

KST = timezone(timedelta(hours=9))
END = datetime(2026,12,28,9,tzinfo=KST)
HOST = Path('refine/runs/T-017/host')
PROBE = """
import json, os, pathlib, re, time
base = pathlib.Path('refine/runs/T-017')
assert base.is_dir()
jobs = []
done = failures = 0
last = last_success = last_failure = 0
for pattern in ('E*/pid','E*/*/pid','E*/*/*/pid'):
    for pidfile in base.glob(pattern):
        directory = pidfile.parent
        if not re.fullmatch(r'E[0-9]{3}(/[A-Za-z0-9_.-]+){0,2}',directory.relative_to(base).as_posix()):
            continue
        marker = directory/'exit'
        if marker.exists() and marker.stat().st_mtime >= pidfile.stat().st_mtime:
            rc = marker.read_text().strip()
            if not rc.isdecimal():
                raise RuntimeError('unfinished marker')
            last = max(last,marker.stat().st_mtime)
            # E011 stores its exit and PID in the parent of its result folder.
            done_file = directory/'done.json'
            if directory == base/'E011':
                done_file = directory/'adaptive400/done.json'
            if rc == '0' and done_file.is_file() and done_file.stat().st_mtime>=pidfile.stat().st_mtime:
                last_success = max(last_success, marker.stat().st_mtime)
            if rc not in ('0','75'):
                last_failure = max(last_failure, marker.stat().st_mtime)
            done += rc == '0'
            failures += rc not in ('0','75')
            continue
        pid = int(pidfile.read_text().strip())
        if pid <= 1:
            raise ValueError('invalid pid')
        proc = pathlib.Path('/proc')/str(pid)
        try:
            live = ((proc/'cwd').resolve(strict=True)==pathlib.Path.cwd() and
                    (proc/'stat').read_text().split(') ')[-1][0] not in 'ZX')
        except FileNotFoundError:
            live = False
        stamps = [pidfile.stat().st_mtime]
        for name in ['worker.log','progress.json','done.json']:
            p = directory/name
            if p.is_file():
                stamps.append(p.stat().st_mtime)
        job = dict(stage=directory.relative_to(base).as_posix(),pid=pid,
                   live=live,updated=max(stamps))
        if (directory/'progress.json').is_file():
            progress = json.loads((directory/'progress.json').read_text())
            for key in ('completed','n'):
                if type(progress.get(key)) is int:
                    job[key] = progress[key]
        jobs.append(job)
for marker in base.glob('E*/queue*/exit'):
    rc = marker.read_text().strip()
    if rc.isdecimal() and rc not in ('0','75'):
        last_failure = max(last_failure,marker.stat().st_mtime)
print(json.dumps(dict(stop=(base/'STOP').exists(),jobs=jobs,completed=done,
                      failures=failures,last=last,success=last_success,
                      failure=last_failure,now=time.time())))
"""


def classify(status, agent):
    if status['stop']:
        return 'stopped'
    jobs = status['jobs']
    if any(not j['live'] for j in jobs):
        return 'missing_exit'
    if any(status['now']-j['updated'] >= 900 for j in jobs):
        return 'stalled'
    if jobs:
        return 'running'
    return 'researching' if agent else 'idle'


def probe():
    cmd = ['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
           '-o','ConnectTimeout=8','-p','2222','hbcho@10.100.16.75',
           'cd /mnt/c/repo/biteAssembly && python3 -B -']
    reply = subprocess.run(cmd,input=PROBE,text=True,capture_output=True,timeout=30,check=True)
    return json.loads(reply.stdout)


def busy():
    with (HOST/'recall.lock').open('a') as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def already_called(now, log):
    prefix = now.strftime('%Y%m%d-%H%M')[:-1]
    return any(line.startswith(prefix) and ' hourly started' in line for line in log.splitlines())


def outcome(status, state, log):
    """Do not equate a clean agent exit with an experiment start."""
    if state in ('stopped','stalled','missing_exit','researching','running'):
        return state
    calls = re.findall(r'^(\d{8}-\d{6}) hourly started(?: id=(\S+))?$',log,re.M)
    if not calls:
        return 'idle'
    stamp,owner = calls[-1]
    start = datetime.strptime(stamp,'%Y%m%d-%H%M%S').replace(tzinfo=KST)
    if (HOST/'remote.blocked').exists():
        return 'approval_blocked'
    if status.get('failure',0) > status.get('success',0):
        return 'experiment_failed'
    if status.get('success',0) >= start.timestamp():
        return 'completed_waiting'
    suffix = ' id='+re.escape(owner) if owner else ''
    exits = re.findall(r'^\d{8}-\d{6} hourly exit=(\d+)'+suffix+'$',log,re.M)
    if not exits or exits[-1]!='0':
        return 'session_failed'
    return 'no_experiment'


def save_event(event):
    line = json.dumps(event,sort_keys=True)+'\n'
    with (HOST/'heartbeat.jsonl').open('a') as handle:
        handle.write(line)
    tmp = HOST/f'.latest-{os.getpid()}.tmp'
    tmp.write_text(line)
    tmp.replace(HOST/'latest.json')


def check(dry=False, audit=False):
    now = datetime.now(KST)
    if now>=END or (HOST/'STOP').exists() or (HOST.parent/'STOP').exists():
        return dict(time=now.isoformat(),state='stopped')
    event = dict(time=now.isoformat(),requested=False)
    try:
        status = probe()
        agent = busy()
        state = classify(status,agent)
        log = HOST/'events.log'
        history = log.read_text() if log.exists() else ''
        result = outcome(status,state,history)
        event.update(outcome=result, alert=result in ('stalled','missing_exit','approval_blocked',
                     'experiment_failed','session_failed','no_experiment'),
                     remote_blocked=(HOST/'remote.blocked').exists(),
                     idle_seconds=max(0,int(status['now']-status['last'])) if
                     not status['jobs'] and status.get('last') else None,
                     state=state,agent=agent,jobs=status['jobs'],finished=status['completed'],
                     failed=status['failures'])
    except (subprocess.SubprocessError,OSError,ValueError,KeyError) as exc:
        event.update(state='unknown',outcome='unknown',alert=True,error=type(exc).__name__)
        return event
    # The hourly timer stays active. Bridge gaps between planned runs at ten-minute ticks.
    if dry or audit or agent or state not in ('idle','missing_exit','stalled'):
        return event
    if not history or already_called(now,history) or event['remote_blocked']:
        return event
    # Avoid repeatedly invoking a failing session, or competing with a stalled process.
    if result in ('session_failed','experiment_failed','missing_exit','stalled'):
        starts = sum(line.startswith(now.strftime('%Y%m%d-%H')) and ' hourly started' in line
                     for line in history.splitlines())
        if starts >= 2:
            event['backoff'] = True
            return event
    current = datetime.now(KST)
    if (now.minute == 0 or busy() or (HOST/'STOP').exists() or (HOST.parent/'STOP').exists()
            or (HOST/'remote.blocked').exists() or current >= END or
            current.strftime('%Y%m%d-%H%M')[:-1] != now.strftime('%Y%m%d-%H%M')[:-1]):
        return event
    try:
        result = subprocess.run(['systemctl','--user','start','--no-block','t017-research.service'],
                                capture_output=True,timeout=15)
        event['requested'] = result.returncode==0
    except (subprocess.SubprocessError,OSError):
        event['requested'] = False
    if not event['requested']:
        event.update(error='start_failed',alert=True)
    return event


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--audit',action='store_true')
    args=parser.parse_args()
    record=check(args.dry_run,args.audit)
    line=json.dumps(record,sort_keys=True)
    print(line)
    if not args.dry_run:
        save_event(record)
