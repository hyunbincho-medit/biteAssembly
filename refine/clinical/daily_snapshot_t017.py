"""Runs after the heartbeat probe on 160. Return verified experiment totals only."""
import hashlib
import json
import re
import time
from pathlib import Path

BASE=Path('refine/runs/T-017')
ARMS={'E038':'mutual','E041':'keep','E045':'keep'}
COMPARABLE={'E022','E033','E035','E036','E038','E041','E045','E067',
            'E096','E097','E098','E099','E100','E101'}

def read(p):
    return json.loads(p.read_text())

def load(folder,meta):
    d=read(folder/'done.json')
    blob=(folder/'summary.json').read_bytes()
    if d['manifest']!=meta or hashlib.sha256(blob).hexdigest()!=d['summary']:
        raise ValueError('inconsistent summary')
    return d,json.loads(blob)

def metrics(s):
    out=[]
    for level in ('L0','L4','L6'):
        a=s[level]['vs_baseline']
        if a['n']!=1200:
            raise ValueError('wrong sample size')
        out.append(dict(n=a['n'],base=a['before']['mean'],new=a['after']['mean'],
                        base5=a['before']['over5'],new5=a['after']['over5'],
                        new_over=a['new5'],worse=a['ge1'],loss=a.get('loss_up'),
                        gain=a.get('loss_down')))
    return out


def penetration(summary):
    """Only fixed-size aggregates. Keep original and additional cohorts separate."""
    columns=('n','median','p95','in_range','over','gap','deep','pen_frac',
             'rmse_median','rmse_p95','over2','over5','flip','precision','recall')
    def compact(row):
        if row['n'] != 64:
            raise ValueError('unexpected penetration cohort')
        return {k: row[k] for k in columns if k in row}
    out={}
    for tag in ('screen','repeat','extra_screen','extra_repeat'):
        if tag not in summary:
            continue
        data=summary[tag]['all']
        result={'gt':compact(data['gt'])}
        for level in ('L0','L4','L6'):
            result[level]={k:compact(data[level][k]) for k in ('base','prior','trial') if k in data[level]}
        out[tag]=result
    return out

def snapshot():
    result=dict(time=int(time.time()),results=[],issues=[],stop=(BASE/'STOP').exists())
    for path in sorted(BASE.glob('E[0-9][0-9][0-9]/*/exit')):
        d=path.parent
        key=d.relative_to(BASE).as_posix()
        exp=d.parent.name
        if exp<'E022' or not re.fullmatch('E[0-9]{3}/[A-Za-z0-9_-]+',key) or d.name.startswith('queue'):
            continue
        if not (d/'pid').is_file():
            continue
        info=dict(name=key,end=int(path.stat().st_mtime))
        try:
            if path.read_text().strip()!='0':
                info['state']='실행 중단'
            else:
                meta=hashlib.sha256((d/'manifest.json').read_bytes()).hexdigest()
                done,summary=load(d,meta)
                info.update(state={True:'통과',False:'미통과'}.get(done.get('passed'),'완료'),n=done['n'])
                if key in ('E102/points1','E103/mesh1','E104/retain1'):
                    info['penetration']=penetration(summary)
                    if 64*len(info['penetration'])!=done['n']:
                        raise ValueError('penetration count')
                    info['state']={'E102':'측정 완료','E103':'접촉 기준 미달','E104':'깊이 개선 기준 미달'}[exp]
                if exp in COMPARABLE:
                    stages={}
                    for tag in ('screen','repeat'):
                        if tag not in summary:
                            continue
                        mark,stat=load(d/tag,meta)
                        if stat!=summary[tag] or mark['n']!=1200:
                            raise ValueError('stage')
                        stages[tag]=metrics(stat[ARMS[exp]] if exp in ARMS else stat)
                    if len(stages)*1200!=done['n']:
                        raise ValueError('count')
                    info['stages']=stages
            result['results'].append(info)
        except (OSError,KeyError,ValueError,TypeError):
            result['issues'].append(key)
    result['results'].sort(key=lambda x:x['end'])
    return result

if __name__=='__main__':
    print(json.dumps(snapshot(),allow_nan=False))
