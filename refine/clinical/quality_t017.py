"""D-027 auxiliary audit of frozen T-017 outputs. Train only, no prediction."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
from statistics import mean,median

import numpy as np
from scipy.spatial import cKDTree
from align.base_cut_apply import apply_cut
from bitedata.poses import pose_rng
from bitedata.sampling import sample_surface
from meditmesh import load_set
from .batch import selected
from .pilot import ROOT,digest,inputs,save,table
from .study_anchor_t017 import OUT as ANCHOR
from .study_gate_t017 import SOURCE, OUT as GATE, verify
from .study_motion import completed,require_resources,read
from .relations import PARAMS,LEVELS

OUT = ROOT/'E014/quality1'
LEGACY = ROOT/'E001/legacy1'
CHECK = '28f84dcfd39c7b67a459e460b4c92881ea10e34a04418ba42663f9a5a2cd78b9'


def points(name,row):
    meshes = load_set(name,jaws=('upper','lower'))
    rng = pose_rng(name,0)
    up = sample_surface(*meshes['upper'],8192,rng)[0]
    # Reproduce the RNG state after the upper cut without saving GT points.
    sample_surface(*apply_cut(*meshes['upper'],row,'upper'),8192,rng)
    low = sample_surface(*meshes['lower'],8192,rng)[0]
    return up,low


def audit_legacy(params):
    meta = read(LEGACY/'manifest.json')
    assert digest(LEGACY/'manifest.json')==read(LEGACY/'done.json')['manifest']
    assert digest(PARAMS)==meta['params']
    for f in ('bitedata/poses.py','bitedata/sampling.py','bitedata/extract_points.py','align/base_cut_apply.py'):
        assert digest(Path(f))==meta['code'][Path(f).name]
    cases = inputs(8)
    assert len(cases)==8
    for i,pair in enumerate(cases):
        require_resources()
        assert [digest(p) for p in pair]==meta['inputs'][i]
        name = pair[0].parent.name
        path = LEGACY/'points'/(name+'.npz')
        assert digest(path)==read(LEGACY/f'{i:04}.json')['points_hash']
        with np.load(path) as archive:
            for key,x in zip(('upper_full_p','lower_full_p'),points(name,params[name])):
                assert x.shape==(8192,3) and np.array_equal(x,archive[key])
    print(datetime.now(),'legacy_match',8,flush=True)


def freeze():
    require_resources()
    assert completed(GATE,1200)['checks']==verify()
    assert digest(GATE/'summary.json')==read(GATE/'done.json')['summary']
    screen = ANCHOR/'screen'
    done = read(screen/'done.json')
    assert done['n']==1200 and done['summary']==CHECK==digest(screen/'summary.json')
    assert digest(ANCHOR/'manifest.json')==done['manifest']
    cfg = read(ANCHOR/'manifest.json')
    assert cfg['inputs'][:1200]==read(SOURCE/'manifest.json')['hashes']
    return dict(code=digest(Path(__file__)),source=digest(SOURCE/'summary.json'),
                gate=digest(GATE/'summary.json'),anchor=CHECK,params=cfg['params'],
                split=cfg['split'],seed=0,threshold=.5,inputs=cfg['inputs'][:1200])


def collect(i,gap):
    name = f'{i:04}.json'
    tag = f'block{1+(i-500)//400}'
    a,b,c = [read(p/name) for p in (SOURCE/tag,GATE/tag,ANCHOR/'screen')]
    assert a['controls']==b['controls']==c['controls']
    trials = {}
    for j,level in enumerate(LEVELS):
        assert all(x['trials'][j]['level']==level for x in (a,b,c))
        control = a['controls'][j]
        assert a['trials'][j]['retain']==b['trials'][j]['retain']==c['trials'][j]['retain']
        methods = dict(initial=control['initial'],baseline=control['baseline'],e009=a['trials'][j]['retain'],
                       e012=a['trials'][j]['result'],e013=b['trials'][j]['result'],e014=c['trials'][j]['result'])
        trials[f'L{level}'] = {k:[round(x['rmse'],10),x['lost']] for k,x in methods.items()}
    return dict(gap=gap,floating=gap>.5,trials=trials)


def summarize(rows):
    group = {}
    for level in rows[0]['trials']:
        seq = [r['trials'][level] for r in rows]
        result = {}
        for k in seq[0]:
            values = [x[k][0] for x in seq]
            result[k] = dict(mean=mean(values),median=median(values),over5=sum(v>5 for v in values))
            for ref in ('initial','baseline'):
                delta = [round(x[k][0]-x[ref][0],10) for x in seq]
                loss = [x[k][1]-x[ref][1] for x in seq]
                result[k]['vs_'+ref] = dict(worse=sum(v>0 for v in delta),ge1=sum(v>=1 for v in delta),
                                            loss_up=sum(v>0 for v in loss),loss_down=sum(v<0 for v in loss))
        group[level]=result
    return dict(n=len(rows),levels=group)


def run():
    cfg = freeze()
    meta = OUT/'manifest.json'
    assert not meta.exists()
    save(meta,cfg)
    print(datetime.now(),os.getpid(),digest(meta),flush=True)
    params = table(PARAMS)
    audit_legacy(params)
    pairs = selected(500,1700)
    assert len(pairs)==1200
    for n,(pair,hashes) in enumerate(zip(pairs,cfg['inputs'],strict=True),1):
        require_resources()
        assert [digest(p) for p in pair]==hashes
        name = pair[0].parent.name
        upper,lower = points(name,params[name])
        gap = float(cKDTree(lower.astype(float)).query(upper.astype(float))[0].min())
        assert np.isfinite(gap) and gap>=0
        i = 499+n
        save(OUT/f'{i:04}.json',collect(i,gap))
        save(OUT/'progress.json',dict(completed=n,n=1200))
        if n==1 or n%50==0:
            print(datetime.now(),n,flush=True)
    assert cfg==freeze()
    rows = [read(OUT/f'{i:04}.json') for i in range(500,1700)]
    summary = dict(all=summarize(rows))
    for flag,key in ((False,'le05'),(True,'gt05')):
        part = [r for r in rows if r['floating']==flag]
        summary[key] = summarize(part) if part else dict(n=0)
    assert summary['le05']['n']+summary['gt05']['n']==1200
    for key,path in [('e012',SOURCE),('e013',GATE),('e014',ANCHOR/'screen')]:
        for level,s in read(path/'summary.json').items():
            full = summary['all']['levels'][level][key]
            assert abs(full['mean']-s['vs_initial']['after']['mean'])<1e-9
            assert full['vs_initial']['ge1']==s['vs_initial']['ge1']
    require_resources()
    save(OUT/'summary.json',summary)
    save(OUT/'done.json',dict(n=1200,manifest=digest(meta),summary=digest(OUT/'summary.json')))
    print(datetime.now(),'complete',flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
