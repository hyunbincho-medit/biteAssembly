"""One foreground SSH channel. Answer only STOP checks for the E021 remainder queue."""
from pathlib import Path
import subprocess
import time

BASE = Path('refine/runs/T-017')


def clear():
    return time.time()<1798416000 and not any((BASE/p).exists() for p in
           ('STOP','host/STOP','host/remote.blocked'))


def run():
    if not clear():
        raise SystemExit(75)
    command = ('cd /data1/hbcho/biteAssembly/refine/runs/T-017/work && test ! -e refine/runs/T-017/STOP && '
               'PYTHONPATH=refine/runs/T-017/E001/compat TZ=Asia/Seoul OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '
               'nice -n 10 refine/runs/T-017/E001/env/bin/python -Bu -m refine.clinical.queue_route_t017')
    with subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
                           '-o','ConnectTimeout=10','-p','22','hbcho@10.100.16.160',command],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as remote:
        for line in remote.stdout:
            if line!='T017_HOST_STOP_CHECK\n' or not clear():
                remote.stdin.close()
                raise SystemExit(75)
            print('clear',file=remote.stdin,flush=True)
        raise SystemExit(remote.wait())


if __name__=='__main__':
    run()
