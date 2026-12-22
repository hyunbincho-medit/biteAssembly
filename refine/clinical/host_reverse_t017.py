"""Answer Host STOP checks for one verified E067 PID and manifest."""
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
from .host_center_t017 import clear


def run(pid,meta):
    if not clear() or pid<=1 or not re.fullmatch('[0-9a-f]{64}',meta):
        raise SystemExit(75)
    from .check_aligned_depth_t017 import check,seal,OUT
    if not __debug__ or seal(OUT)['sha256']!='f9425345ac29259d1313a553831f7d5cbb449934fc14a6a5ed5d701399a2327e' or not check():
        raise SystemExit(76)
    queue = Path('refine/clinical/queue_reverse_t017.py')
    code = sha256(queue.read_bytes()).hexdigest()
    if not clear() or code!='55bfabcb40973fcc9f140e479bb46103d2b2de750ad6691291246e955af1cc92':
        raise SystemExit(76)
    adapter = Path('refine/clinical/handoff160_t017.py')
    ah = sha256(adapter.read_bytes()).hexdigest()
    command = ('cd /data1/hbcho/biteAssembly/refine/runs/T-017/work && test ! -e refine/runs/T-017/STOP && '
               f'echo "{code}  {queue}" | sha256sum --status -c - && '
               f'echo "{ah}  {adapter}" | sha256sum --status -c - && '
               'TZ=Asia/Seoul OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '
               'nice -n 10 /usr/bin/python3 -Bu -m '
               f'refine.clinical.handoff160_t017 reverse {pid} {meta}')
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
    run(int(sys.argv[1]),sys.argv[2])
