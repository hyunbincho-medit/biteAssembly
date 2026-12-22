"""Independent arithmetic and pose audit. Print only aggregate statistics."""
from hashlib import sha256
import json
from math import acos, degrees, isclose, isfinite
from pathlib import Path
from statistics import mean, median
import sys
import time

BASE = Path('refine/runs/T-017')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def angle(a,b):
    trace = sum(a[i][j]*b[i][j] for i in range(3) for j in range(3))
    return degrees(acos(min(1,max(-1,(trace-1)/2))))


def guard():
    if (BASE/'STOP').exists() or time.time()>=1798416000:
        raise SystemExit(75)


def audit(folder, tags, start, count):
    guard()
    root = BASE/folder
    meta = digest(root/'manifest.json')
    groups = [[],[],[]]
    for b,tag in enumerate(tags):
        path = root/tag
        done = read(path/'done.json')
        assert done['n']==count and done['manifest']==meta
        assert done['summary']==digest(path/'summary.json')
        assert len(list(path.glob('[0-9][0-9][0-9][0-9].json')))==count
        for i in range(start+b*count,start+(b+1)*count):
            guard()
            row = read(path/f'{i:04}.json')
            for j,(level,trial,control) in enumerate(zip((0,4,6),row['trials'],row['controls'],strict=True)):
                assert trial['level']==control['level']==level
                res,old,init = trial['result'],trial['retain'],control['initial']
                info = trial['info']
                if 'action' in info:
                    if info['action']=='damp':
                        before = angle(init['pose'],old['pose'])
                        after = angle(init['pose'],res['pose'])
                        assert isclose(before,2*after,abs_tol=1e-6)
                        assert info['overlap']>=.7
                        assert all(res['stats'][k]<=old['stats'][k] for k in ('depth_mm','suspected_mm2'))
                    else:
                        assert res==old
                else:
                    assert res==(init if info['fallback'] else old)
                groups[j].append((init,control['baseline'],old,res))
    if len(tags)>1:
        assert (root/'exit').read_text().strip()=='0'
        done = read(root/'done.json')
        assert done['n']==count*len(tags) and done['manifest']==meta
        assert done['summary']==digest(root/'summary.json')
        path = root
    print(folder,digest(path/'summary.json'))
    for key,rows in zip(('L0','L4','L6'),groups):
        s = read(path/'summary.json')[key]
        data = [[round(r[k]['rmse'],10) for r in rows] for k in range(4)]
        y = data[-1]
        assert all(map(isfinite,y))
        for k,name in enumerate(('initial','baseline','retain')):
            pair = s['vs_'+name]
            for col,x in (('before',data[k]),('after',y)):
                assert isclose(mean(x),pair[col]['mean'],abs_tol=1e-10)
                assert isclose(median(x),pair[col]['median'],abs_tol=1e-10)
                assert sum(t>5 for t in x)==pair[col]['over5']
            dx = [round(a-b,10) for a,b in zip(y,data[k])]
            for name2,value in dict(ge1=sum(t>=1 for t in dx),worse=sum(t>0 for t in dx),
                                    better=sum(t<0 for t in dx),new5=sum(a>5>=b for a,b in zip(y,data[k]))).items():
                assert value==pair[name2]
            if 'loss_up' in pair:
                assert sum(row[3]['lost']>row[k]['lost'] for row in rows)==pair['loss_up']
        p = s['vs_retain']
        print(key,s.get('actions',{}),'mean,median,ge1,over5',round(mean(y),6),round(median(y),6),
              s['vs_initial']['ge1'],sum(x>5 for x in y),'vs009',p['better'],p['worse'],p['new5'],
              [round(x,6) for x in p['mean_ci']],p['loss_up'],p['loss_down'])


if __name__=='__main__':
    if 'gate' in sys.argv:
        audit('E013/gate1',['block1','block2','block3'],500,400)
    if 'screen' in sys.argv:
        audit('E014/anchor1',['screen'],500,1200)
    if 'fresh' in sys.argv:
        audit('E014/anchor1',['fresh1','fresh2','fresh3'],1700,400)
