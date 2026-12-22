"""Audit fixed T-017 D-034 aggregates and paired adverse events on machine 160."""
from pathlib import Path
import numpy as np
from . import penetration_eval_t017 as ev,penetration_backoff_t017 as trial
from .motion_guard import rigid

def verify(folder):
    assert (folder/'exit').read_text().strip()=='0'
    done=ev.read(folder/'done.json')
    for k in ('manifest','summary'):
        assert ev.digest(folder/(k+'.json'))==done[k]
    manifest=ev.read(folder/'manifest.json')
    assert manifest['prior']==ev.META
    for key,expected in manifest['code'].items():
        assert ev.digest(Path(__file__).with_name(key))==expected
    sections=ev.read(folder/'summary.json')
    rows={}
    for stage,start,end in manifest['ranges']:
        batch=[]
        for i in range(start,end):
            ev.guard()
            tag=stage.removeprefix('extra_')
            z=ev.read(folder/stage/f'{i:04}.json')
            assert z['gap']==ev.flags(tag,i)
            if 'pose' in z:
                old=ev.read(ev.PRIOR/tag/f'{i:04}.json')
                for k,t in zip(('L0','L4','L6'),old['trials'],strict=True):
                    a,b=z[k]['prior'],z[k]['trial']
                    p,q=np.array(t['result']['pose']),np.array(z['pose'][k])
                    assert rigid(q) and np.array_equal(p[:3,:3],q[:3,:3])
                    shift=np.linalg.norm(p[:3,3]-q[:3,3])
                    assert shift<=.10000001 and abs(a['rmse']-b['rmse'])<=shift+1e-8
                    assert abs(t['result']['rmse']-a['rmse'])<1e-7 and b['frac']<=a['frac']+1e-12
                    if z['action'][k]=='released':
                        assert shift>0 and z['mesh'][k][2]<=z['mesh'][k][1]-.01
                    else:
                        assert not shift
                    if folder==trial.OUT:
                        assert b['lost']<=a['lost']
            batch.append(z)
        assert ev.report(batch)=={k:v for k,v in sections[stage].items() if k!='change'}
        if 'change' in sections[stage]:
            assert trial.summary(batch)==sections[stage]
        rows[stage]=batch
    allrows=sum(rows.values(),[])
    assert len(allrows)==done['n']
    assert ev.report(allrows)=={k:v for k,v in sections['combined'].items() if k!='change'}
    print(folder.parent.name,'records checked',done['n'],done['summary'])
    return rows

def comparison(rows):
    for k in ('L0','L4','L6'):
        s=trial.summary(rows)
        x,y=s['all'][k]['prior'],s['all'][k]['trial']
        d=s['change'][k]
        fields=['over','in_range','pen_frac','rmse_median','rmse_p95','over2','over5','recall']
        print(k,'changed',d['actions'].get('released',0),'lost + -',d['more_lost'],d['less_lost'],
              'new2/5',d['new2'],d['new5'],'dRMSE',round(d['rmse_delta'],7),'worst',round(d['worst'],6),
              'mesh>0.2',d['peak_over02'])
        print('prior/trial',[[round(m[f],8) if m[f] is not None else None for f in fields] for m in (x,y)])
    return s

def main():
    ev.source()
    first=verify(ev.OUT)
    second=verify(ev.ROOT/'E103/mesh1')
    follow=verify(trial.OUT)
    for t in first:
        for a,b,c in zip(first[t],second[t],follow[t],strict=True):
            assert a['gt']==b['gt']==c['gt']
            for k in ('L0','L4','L6'):
                for f in ('maximum','frac','rmse'):
                    assert a[k]['prior'][f]==b[k]['prior'][f]==c[k]['prior'][f]
    for prefix in ('','extra_'):
        print('cohort',prefix or 'design')
        batch=[follow[prefix+s] for s in ('screen','repeat')]
        comparison(sum(batch,[]))
        for rows in batch:
            s=trial.summary(rows)
            for k in ('L0','L4','L6'):
                a,b=s['all'][k]['prior'],s['all'][k]['trial']
                d=s['change'][k]
                ok=(d['rmse_delta']<=.001 and d['new2']==d['new5']==d['ge05']==d['more_lost']==0
                    and b['over']<=a['over'] and b['in_range']>=a['in_range'] and b['rmse_p95']<=a['rmse_p95']+.001)
                if not ok:print('failed stage',prefix,k)
    print('aggregate audit complete')

if __name__=='__main__' and __debug__:
    main()
