"""One approved train pipeline. Each handoff verifies the preceding experiment."""
import fcntl
import json
from pathlib import Path
import re
import subprocess
import sys
from .host_center_t017 import clear
from .heartbeat import HOST

FIRST = (9606,'6db870c1154d88a711d9f1e19ee039fdbb8d6bc870ee68ffa26ff810ae36d21d')
PLAN = (('mutual','E038/mutual1'), ('replicate','E041/replicate1'),
        ('rescore','E045/rescore1'), ('region','E067/region1'),
        ('reverse','E074/reverse1'), ('e079','E079/bounded1'))
# Inspect only the newly dispatched run. No data leaves the server.
LOOKUP = """
import json,hashlib,time,sys
from pathlib import Path
root=Path('refine/runs/T-017')
p=root/sys.argv[1]
def guard():
    if (root/'STOP').exists() or time.time()>=1798416000:
        raise SystemExit(75)
guard()
if (p.parent/'queue1/exit').read_text().strip()!='0':
    raise SystemExit(76)
if not p.exists():
    print('null')
    raise SystemExit()
for _ in range(60):
    guard()
    if (p/'pid').exists() and (p/'manifest.json').exists():
        print(json.dumps([int((p/'pid').read_text()),hashlib.sha256((p/'manifest.json').read_bytes()).hexdigest()]))
        break
    time.sleep(1)
else:
    raise SystemExit(76)
"""

def follow():
    pid,meta=FIRST
    for module,target in PLAN:
        if not clear():
            raise SystemExit(75)
        print('waiting',target,pid,flush=True)
        subprocess.run([sys.executable,'-B','-m','refine.clinical.host_'+module+'_t017',
                        str(pid),meta],check=True)
        if not clear():
            raise SystemExit(75)
        command=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
                 '-o','ConnectTimeout=10','hbcho@10.100.16.160',
                 'cd /data1/hbcho/biteAssembly/refine/runs/T-017/work && python3 -IB - '+target]
        result=json.loads(subprocess.check_output(command,input=LOOKUP,text=True,timeout=80))
        if result is None:
            print('gate closed',target,flush=True)
            break
        pid,meta=result
        if type(pid)!=int or pid<=1 or not re.fullmatch('[0-9a-f]{64}',meta):
            raise SystemExit(76)
        print('dispatched',target,pid,meta,flush=True)

if __name__=='__main__':
    with (HOST/'plan160.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        follow()
