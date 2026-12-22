"""Read-only complement to observe_stages_t017. E012 has no passed field.

May run on stdin. Never emit log contents, paths from the run or case data.
"""
from pathlib import Path
from hashlib import sha256
import json
import os
import re
import time

ROOT = Path('refine/runs/T-017')
TAGS = ('pilot','block1','block2','block3')
MANIFEST = 'b8bef5c4146cadd4103d0bf6d23cf9761551c0c79410fb953854e92b91d10351'
SUMMARY = '6139544df6f694742f5da582a4c038295a256928ea40592ce87368f96bcbd7f2'
PILOT = '160b8428c265b3319ef70bd6706a584540a415f41f2980b20c75e27d2fd12f84'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def locked(folder):
    st = (folder/'worker.lock').stat()
    key = r'\b0*%x:0*%x:%d\b'%(os.major(st.st_dev),os.minor(st.st_dev),st.st_ino)
    return bool(re.search(key,Path('/proc/locks').read_text(),re.I))


def check(folder,manifest,summary,pilot):
    assert digest(folder/'manifest.json')==manifest
    assert (folder/'exit').read_text().strip()=='0'
    assert not locked(folder) and not (folder/'rejected.json').exists()
    assert json.loads((folder/'progress.json').read_bytes())==dict(
        stage='block3',n=1600,completed=1600,within=400)
    logs = (folder/'worker.log').read_text().splitlines()
    markers = [line.split()[-3] for line in logs if line.split()[-2:]==['400','/400'] and len(line.split())>=3]
    assert markers==list(TAGS)
    hashes = {}
    for i,tag in enumerate(TAGS):
        d = folder/tag
        start = 100+400*i
        assert {p.name for p in d.glob('[0-9]*.json')}=={f'{j:04}.json' for j in range(start,start+400)}
        h = digest(d/'summary.json')
        assert json.loads((d/'done.json').read_bytes())==dict(n=400,manifest=manifest,summary=h)
        hashes[tag] = h
    assert digest(folder/'pilot/done.json')==pilot
    root = json.loads((folder/'done.json').read_bytes())
    assert root['n']==1200 and root['pilot']==400 and root['manifest']==manifest
    assert digest(folder/'summary.json')==root['summary']==summary
    return dict(pilot=400,independent_train=1200,progress=1600,marks=hashes,train_hash=summary)


def run():
    if not __debug__ or Path.cwd()!=Path('/data1/hbcho/biteAssembly/refine/runs/T-017/work') or not ROOT.is_dir():
        raise SystemExit(77)
    if (ROOT/'STOP').exists() or time.time()>=1798416000:
        raise SystemExit(75)
    d = ROOT/'E012/support1'
    try:
        assert (d/'pid').read_text().strip()=='5261'
        assert not any(Path('/proc',str(p)).exists() for p in (5261,5263))
        print('E012',json.dumps(check(d,MANIFEST,SUMMARY,PILOT)))
    except Exception as ex:
        print('E012 UNKNOWN',type(ex).__name__)
    for key in ('E022/moderate1','E026/transfer1','E029/center1','E033/residual1',
                'E035/interleave1','E067/region1','E074/reverse1','E079/bounded1'):
        d = ROOT/key
        try:
            print(key,'locked',locked(d) if d.exists() else 'absent')
        except Exception as ex:
            print(key,'UNKNOWN',type(ex).__name__)


if __name__=='__main__':
    run()
