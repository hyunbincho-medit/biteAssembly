"""One-shot 75 handoff. No timer, service, retry or scheduling. Fail closed on EOF."""
from contextlib import redirect_stdout
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time
from .check_trials_t017 import BASE, audit, digest, guard, read

PRIOR = BASE/'E014/anchor1'
QUEUE = BASE/'E015/queue1'
JOBS = {
    'E015/recapture1': ['study_recapture_t017'],
    'E014/quality3': ['quality_fresh_t017'],
    'E016/fresh1': ['study_relax_t017','fresh1'],
}
CODE = {
    'check_trials_t017.py': '9025cc1a5571e628740d61ee8f4000f7682e05e9ab0c56ae8c8cf8ef41ceb0ee',
    'check_updates_t017.py': '409c2ad2c898d434d3d2297028256ae87aade34be5729fddf20a77a17384ca7d',
    'study_recapture_t017.py': 'cca79fbc755a67c5d06434633a978b98c81f9941f7b943cc4624b105186891b6',
    'recapture_t017.py': '982d21c6742c7b28405e3f937151f75cb4b03d193198d4fb8fb635caec2bed3a',
    'study_relax_t017.py': 'eabc98a76c3c22fa984e7f31fbde3434d049c2b6694b662f90106c3ebf6c490d',
    'relax_t017.py': 'b8de090569a1f2fbf9c442a730bd6c16e6cda484a5a842403f9462b3ebbd4a05',
    'quality_fresh_t017.py': '9615b6d4ab2e7ffba00bb78bc42305e77adca497a7f931779f0098bf50411169',
    'quality_t017.py': 'bc749e94e1fac020581768da93c0f252ef3a3da63ef88cf90e7a1f1a1b9216c9',
    'quality_retry_t017.py': '0fc84a58a3caa8d6dda0fa634597eac63ec33fb1f1b7eb7ba82c42f7d61ae28c',
}
WRAPPER = """
set -Cu
out=$1
shift
echo $$ > "$out/pid"
if test -e refine/runs/T-017/STOP || test "$(date +%s)" -ge 1798416000; then
    rc=75
else
    "$@"
    rc=$?
fi
echo "$rc" > "$out/exit"
exit "$rc"
"""


def confirm():
    guard()
    print('T017_HOST_STOP_CHECK',file=sys.__stdout__,flush=True)
    if not select.select([sys.stdin],[],[],30)[0] or sys.stdin.readline()!='clear\n':
        raise SystemExit(75)
    guard()


def check_code():
    for key,value in CODE.items():
        assert digest(Path(__file__).with_name(key))==value


def predecessor():
    assert (PRIOR/'pid').read_text().strip()=='6796'
    assert digest(PRIOR/'manifest.json')=='06a98cc304ada6496585839543b55b4760f53b4b33f821bc18b2f7ee532d6d0a'
    if not (PRIOR/'exit').exists():
        fd = os.pidfd_open(6796)
        try:
            assert Path('/proc/6796/cwd').resolve()==Path.cwd()
            assert Path('/proc/6798/stat').read_text().split(') ')[-1].split()[1]=='6796'
            assert b'study_anchor_t017' in Path('/proc/6798/cmdline').read_bytes()
            print(datetime.now(),'waiting for E014',flush=True)
            while not select.select([fd],[],[],60)[0]:
                confirm()
                assert time.time()-(PRIOR/'progress.json').stat().st_mtime < 900
        finally:
            os.close(fd)
    confirm()
    assert (PRIOR/'exit').read_text().strip()=='0'
    assert read(PRIOR/'progress.json')==dict(completed=2400,n=2400,stage='fresh3',within=400)
    assert read(PRIOR/'done.json')['decision']=='completed'
    assert 'complete' in (PRIOR/'worker.log').read_text().splitlines()[-1]
    with (PRIOR/'worker.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        audit('E014/anchor1',['screen'],500,1200)
        audit('E014/anchor1',['fresh1','fresh2','fresh3'],1700,400)
    from .study_recapture_t017 import check_source
    check_source()
    print(datetime.now(),'verified E014',flush=True)


def launch(tag):
    from .study_motion import require_resources
    check_code()
    out = BASE/tag
    if out.exists():
        print(datetime.now(),tag,'already exists, skipped',flush=True)
        return
    env = dict(os.environ)
    if tag=='E014/quality3':
        env['PYTHONPATH'] = str(BASE/'E001/compat')
    module,*args = JOBS[tag]
    confirm()
    require_resources()
    if os.getloadavg()[0]>=8:
        raise SystemExit(76)
    available = next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    if int(available.split()[1])<=12000000:
        raise SystemExit(76)
    out.mkdir()
    with (out/'worker.log').open('x') as log:
        child = subprocess.Popen(['bash','-c',WRAPPER,'t017',str(out),sys.executable,
                                  '-Bu','-m','refine.clinical.'+module,*args],
                                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                 start_new_session=True,env=env)
    print(datetime.now(),tag,'dispatched',child.pid,flush=True)


def chain():
    check_code()
    predecessor()
    launch('E015/recapture1')
    launch('E014/quality3')
    folder = BASE/'E016/screen1'
    if (folder/'exit').exists() and (folder/'exit').read_text().strip()=='0':
        from .study_relax_t017 import advance,freeze
        if advance(read(folder/'summary.json')):
            from .check_updates_t017 import audit as review
            review('screen1')
            freeze('fresh1')
            launch('E016/fresh1')
            return
    print(datetime.now(),'E016 gate closed',flush=True)


def main():
    confirm()
    os.umask(0o077)
    QUEUE.mkdir(parents=True)
    rc = 1
    with (QUEUE/'queue.lock').open('x') as lock, (QUEUE/'worker.log').open('x') as log:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (QUEUE/'supervisor.pid').write_text(str(os.getpid()))
        (QUEUE/'manifest.json').write_text(json.dumps(dict(code=CODE,chain=digest(Path(__file__)),
                                                          jobs=JOBS,prior=6796),sort_keys=True))
        try:
            with redirect_stdout(log):
                # Keep the handshake on the SSH channel, never in the research log.
                chain()
            rc = 0
        except SystemExit as exc:
            rc = exc.code
            raise
        except Exception as exc:
            print(datetime.now(),type(exc).__name__,file=log)
            raise
        finally:
            (QUEUE/'exit').write_text(str(rc))


if __name__=='__main__':
    main()
