"""Post hoc D-027 summaries. Run only on completed E015 or E017 replication outputs."""
import sys
from .check_strata_t017 import ANCHOR, BASE, guard, sealed, read, digest, stats


def audit(method):
    guard()
    assert method in ('recapture-screen','recapture-repeat','dense')
    screen = method=='recapture-screen'
    dense = method=='dense'
    q = BASE/('E014/quality2' if screen else 'E014/quality3')
    out = BASE/('E017/dense1' if dense else 'E015/recapture1')
    for root in (q,out):
        assert (root/'exit').read_text().strip()=='0'
    sealed(q,1200,digest(q/'manifest.json'))
    cfg = read(q/'manifest.json')
    assert cfg['threshold']==.5 and cfg['seed']==0
    assert cfg['anchor']==digest((ANCHOR/'screen' if screen else ANCHOR)/'summary.json')
    meta = digest(out/'manifest.json')
    sealed(out,read(out/'done.json')['n'],meta)
    key = 'replication' if dense else 'screen' if screen else 'repeat'
    folders = ['fresh1','fresh2'] if dense else [key]
    for block in folders:
        sealed(out/block,400 if dense else 1200,meta)
        assert read(out/block/'summary.json')==read(out/'summary.json')[block]
    start = 500 if screen else 1700
    end = 2500 if dense else start+1200
    groups = {}
    for i in range(start,end):
        guard()
        name = f'{i:04}.json'
        base = 'screen' if screen else f'fresh{1+(i-1700)//400}'
        parent = read(ANCHOR/base/name)
        row = read(out/(base if dense else key)/name)
        assert row['controls']==parent['controls']
        quality = read(q/name)
        flag = quality['gap']>.5
        assert flag==quality['floating']
        for j,k in enumerate(('L0','L4','L6')):
            t = row['trials'][j]
            c = row['controls'][j]
            assert t['previous']==parent['trials'][j]['result']
            assert quality['trials'][k]['e014']==[round(t['previous']['rmse'],10),t['previous']['lost']]
            groups.setdefault((flag,k),[]).append((t['result'],c['initial'],c['baseline']))
    summary = read(out/'summary.json')[key]
    for k in ('L0','L4','L6'):
        all_rows = []
        for flag in (False,True):
            part = groups.get((flag,k),[])
            all_rows.extend(part)
            if len(part)>=5:
                print(k,'gt05' if flag else 'le05',len(part),*stats(part))
        assert len(all_rows)==end-start
        control = summary[k]['vs_initial']
        values = stats(all_rows)
        assert values[2]==control['after']['over5'] and values[4]==control['ge1']
        assert abs(values[0]-control['after']['mean'])<=.00000051
    print('verified',method,meta)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        audit(arg)
