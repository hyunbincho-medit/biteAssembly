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
import hashlib, json, os, pathlib, re, time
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
        # Keep the interrupted tree intact. Only retire its missing-exit alert
        # when the replacement has verified all saved rows under the same manifest.
        if not live and directory==base/'E033/residual1' and pid==17255:
            resumed = base/'E033/resume1'
            origin = resumed/'origin.json'
            if origin.is_file() and (resumed/'pid').is_file():
                info = json.loads(origin.read_text())
                if (info.get('source')=='E033/residual1' and info.get('reused')==1093
                        and info.get('manifest')==hashlib.sha256((directory/'manifest.json').read_bytes()).hexdigest()
                        ==hashlib.sha256((resumed/'manifest.json').read_bytes()).hexdigest()):
                    continue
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
# A live supervisor is validating a handoff even between two workers.
queues=[]
for sup in base.glob('E*/queue*/supervisor.pid'):
    folder=sup.parent
    if (folder/'exit').exists():
        continue
    proc=pathlib.Path('/proc')/sup.read_text().strip()
    try:
        if ((proc/'cwd').resolve(strict=True)==pathlib.Path.cwd() and
            (proc/'stat').read_text().split(') ')[-1][0] not in 'ZX' and
            b'refine.clinical.' in (proc/'cmdline').read_bytes()):
            queues.append(folder.relative_to(base).as_posix())
    except FileNotFoundError:
        pass
for marker in base.glob('E*/queue*/exit'):
    rc = marker.read_text().strip()
    if rc.isdecimal() and rc not in ('0','75'):
        last_failure = max(last_failure,marker.stat().st_mtime)
print(json.dumps(dict(stop=(base/'STOP').exists(),jobs=jobs,queues=queues,completed=done,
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
    if status.get('queues'):
        return 'stalled' if status.get('last') and status['now']-status['last']>=1800 else 'handoff'
    return 'researching' if agent else 'idle'


def probe():
    cmd = ['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
           '-o','ConnectTimeout=8','-p','22','hbcho@10.100.16.160',
           'cd /data1/hbcho/biteAssembly/refine/runs/T-017/work && python3 -B -']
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
    return any(line.startswith(prefix) and (' hourly started' in line or ' event started' in line) for line in log.splitlines())


def outcome(status, state, log):
    """Do not equate a clean agent exit with an experiment start."""
    if state in ('stopped','stalled','missing_exit','researching','running','handoff'):
        return state
    calls = re.findall(r'^(\d{8}-\d{6}) (?:hourly|event) started(?: id=(\S+))?$',log,re.M)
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
    exits = re.findall(r'^\d{8}-\d{6} (?:hourly|event) exit=(\d+)'+suffix+'$',log,re.M)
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


def blocked(now):
    return (now>=END or any(p.exists() for p in
            (HOST/'STOP', HOST.parent/'STOP', HOST/'migrate160/active')))


def recent_failure_count(now):
    # Only scheduled samples count. Retries and reports must not advance this counter.
    try:
        x=json.loads((HOST/'network.json').read_text())
        if 0 <= now.timestamp()-x['stamp'] <= 960:
            return x['count'],x['stamp']
    except (OSError,ValueError,KeyError,TypeError):
        pass
    return 0,0


def check(dry=False, audit=False, permit=False):
    now=datetime.now(KST)
    event=dict(time=now.isoformat(),requested=False)
    if blocked(now):
        return dict(event,state='stopped')
    agent=False if permit else busy()
    log=HOST/'events.log'
    history=log.read_text() if log.exists() else ''
    offline=False
    try:
        status=probe()
        state=classify(status,agent)
        result=outcome(status,state,history)
        event.update(outcome=result,alert=result in ('stalled','missing_exit','approval_blocked',
                     'experiment_failed','session_failed','no_experiment'),
                     remote_blocked=(HOST/'remote.blocked').exists(),
                     idle_seconds=max(0,int(status['now']-status['last'])) if
                     not status['jobs'] and status.get('last') else None,
                     state=state,agent=agent,jobs=status['jobs'],finished=status['completed'],
                     queues=status.get('queues',[]),failed=status['failures'])
    except (subprocess.SubprocessError,OSError,ValueError,KeyError) as exc:
        offline=True
        state=result='unknown'
        event.update(state=state,outcome=result,alert=True,error=type(exc).__name__)
    count,stamp=recent_failure_count(now)
    if not (dry or audit or permit):
        if not offline:
            count=0
        elif now.timestamp()-stamp>=540:
            count+=1
        tmp=HOST/'network.tmp'
        tmp.write_text(json.dumps(dict(count=count,stamp=now.timestamp())))
        tmp.replace(HOST/'network.json')
    if offline:
        event['consecutive_failures']=count
    if (dry or audit or agent or state not in ('idle','missing_exit','stalled','unknown')
            or (offline and count<3) or (HOST/'remote.blocked').exists()
            or already_called(now,history)):
        return event
    # A new completion can trigger analysis immediately. Retry an unchanged
    # problem or an empty plan at most once per hour.
    starts=re.findall(r'^(\d{8}-\d{6}) (?:event|hourly) started',history,re.M)
    if starts:
        start=datetime.strptime(starts[-1],'%Y%m%d-%H%M%S').replace(tzinfo=KST)
        if result!='completed_waiting' and (now-start).total_seconds()<3600:
            event['backoff']=True
            return event
    current=datetime.now(KST)
    if (blocked(current) or (not permit and busy()) or (HOST/'remote.blocked').exists()
            or current.strftime('%Y%m%d-%H%M')[:-1]!=now.strftime('%Y%m%d-%H%M')[:-1]):
        return event
    if permit:
        return dict(event,permitted=True)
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
    parser.add_argument('--permit',action='store_true')
    args=parser.parse_args()
    record=check(args.dry_run,args.audit,args.permit)
    if args.permit:
        if not record.get('permitted'):
            raise SystemExit(1)
        print(record['outcome'])
        raise SystemExit(0)
    line=json.dumps(record,sort_keys=True)
    print(line)
    if not args.dry_run:
        save_event(record)
