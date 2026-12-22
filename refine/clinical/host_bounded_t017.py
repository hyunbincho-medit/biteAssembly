"""Answer Host STOP checks for one verified E074 PID and manifest."""
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
from .host_center_t017 import clear


def run(pid,meta):
    if not clear() or pid<=1 or not re.fullmatch('[0-9a-f]{64}',meta):
        raise SystemExit(75)
    from .check_guarded_relief_t017 import check,OUT
    from .test_guarded_relief_t017 import seal
    if not __debug__ or seal(OUT)['sha256']!='f80a8333fdc37d0d53962627dccd3394b165d15dbd5e8eb5eafed3ea3ef56bca' or not check():
        raise SystemExit(76)
    from .check_bounded_transfer_t017 import check as transferred, OUT as dense
    if seal(dense)['sha256']!='3495287279936fc2992656ecd009d9e16fd166481fb478b7381532473b777a74' or not transferred():
        raise SystemExit(76)
    queue = Path('refine/clinical/queue_bounded_t017.py')
    code = sha256(queue.read_bytes()).hexdigest()
    if not clear() or code!='f3fb6956b297a1c69d12c88128420d615326a2eae030f4a2ecdaa2f09de8444b':
        raise SystemExit(76)
    adapter = Path('refine/clinical/handoff160_t017.py')
    ah = sha256(adapter.read_bytes()).hexdigest()
    command = ('cd /data1/hbcho/biteAssembly/refine/runs/T-017/work && test ! -e refine/runs/T-017/STOP && '
               f'echo "{code}  {queue}" | sha256sum --status -c - && '
               f'echo "{ah}  {adapter}" | sha256sum --status -c - && '
               'TZ=Asia/Seoul OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '
               'nice -n 10 /usr/bin/python3 -Bu -m '
               f'refine.clinical.handoff160_t017 bounded {pid} {meta}')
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
