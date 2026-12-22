"""E102 D-034 comparison on fixed train poses. All inputs and poses stay on 160."""
import fcntl,json,os,time,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from bitedata import SPLIT_CSV
from bitedata.refine import apply
from .pilot import ROOT,load,rms,digest,save
from .batch import selected
from .study_motion import require_resources as resources,read
from .relations import PARAMS
from . import d034_reference_t017 as ref

PRIOR=ROOT/'E098/tilt1'
OUT=ROOT/'E102/points1'
RANGES=(('screen',500,564),('repeat',1700,1764))
META='1da45b47de76e75718c4c3b73d5c15c567318a55f606befb09c964638b70b6b8'
SUMMARY='10c918f5849f0e673dd18f5fc167b60d5b56ca209e2e4de5814693e2b94b2cc5'
def guard():
    resources()
    if Path('../STOP').exists() or time.time()>=1798416000 or not __debug__:
        raise SystemExit(75)

def source():
    guard()
    assert digest(PRIOR/'manifest.json')==META and digest(PRIOR/'summary.json')==SUMMARY
    assert read(PRIOR/'done.json')==dict(manifest=META,n=2400,passed=True,summary=SUMMARY)
    assert (PRIOR/'exit').read_text().strip()=='0'
    cfg=read(PRIOR/'manifest.json')
    assert digest(SPLIT_CSV)==cfg['split'] and digest(PARAMS)==cfg['params']
    for tag,lo in [('screen',500),('repeat',1700)]:
        h=hashlib.sha256()
        for i in range(lo,lo+1200):
            h.update(bytes.fromhex(digest(PRIOR/tag/f'{i:04}.json')))
        assert h.hexdigest()==read(PRIOR/tag/'rows.sha256.json')['sha256']
    return cfg

def jobs(cfg,ranges):
    for tag,lo,hi in ranges:
        for i,p in enumerate(selected(lo,hi),lo):
            yield tag,i,p,cfg['inputs'][i-500]

def fetch(job):
    guard()
    tag,i,p,hashes=job
    assert [digest(x) for x in p]==hashes
    r=read(PRIOR/tag/f'{i:04}.json')
    assert [t['level'] for t in r['trials']]==[0,4,6]
    return r,load(p,i)

def measure(low,ln,x):
    pen=ref.max_penetration_mm(low,ln,x,scale=1.)
    s=ref.contact_metrics(low,ln,x,scale=1.)
    return dict(maximum=pen,frac=s['pen_frac'],contact=s['contact_frac'],
                p01=s['signed_p01'] if np.isfinite(s['signed_p01']) else None)

def score(data,gt,pose,record):
    _,(up,low),(_,ln),_=data
    x=apply(pose,up)
    err=rms(x,apply(gt,up))
    assert abs(record['rmse']-err)<1e-7
    return dict(**measure(low,ln,x),rmse=err,rot=ref.rot_err_deg(pose[:3,:3],gt[:3,:3]),
                precision=record['precision'],recall=record['recall'],lost=record['lost'])

def flags(tag,i):
    d=ROOT/'E014'/('quality2' if tag=='screen' else 'quality3')
    return read(d/f'{i:04}.json')['gap']>.5

def one(job):
    tag,i,*_=job
    row,data=fetch(job)
    _,(up,low),(_,ln),(u,v)=data
    gt=np.linalg.solve(v,u)
    out=dict(gt=measure(low,ln,apply(gt,up)),gap=flags(tag,i))
    for c,t in zip(row['controls'],row['trials'],strict=True):
        guard()
        assert c['level']==t['level']
        out['L'+str(c['level'])]={k:score(data,gt,np.array(z['pose']),z) for k,z in
            [('initial',c['initial']),('base',c['baseline']),('prior',t['result'])]}
    return tag,i,out

def stats(rows):
    if not rows:return dict(n=0)
    a=lambda k:np.asarray([r[k] for r in rows])
    m=a('maximum')
    z=dict(n=len(rows),in_range=int(((m>=.05)&(m<=.2)).sum()),over=int((m>.2).sum()),
        deep=int((m>1).sum()),gap=int((m<0).sum()),median=np.median(m),p95=np.quantile(m,.95),
        pen_frac=a('frac').mean(),contact_frac=a('contact').mean())
    if 'rmse' in rows[0]:
        e=a('rmse')
        z.update(rmse_mean=e.mean(),rmse_median=np.median(e),rmse_p95=np.quantile(e,.95),
            over2=int((e>2).sum()),over2_rate=(e>2).mean(),over5=int((e>5).sum()),
            flip=int((a('rot')>90).sum()),within=[int((e<=x).sum()) for x in (.05,.1,.2,.3)])
        for k in ('precision','recall','lost'):
            vals=[float(r[k]) for r in rows if r[k] is not None]
            z[k]=np.mean(vals) if vals else None
            z[k+'_n']=len(vals)
    return z

def aggregate(rows):
    s=dict(gt=stats([r['gt'] for r in rows]))
    if rows:
        for level in ('L0','L4','L6'):
            s[level]={k:stats([r[level][k] for r in rows]) for k in rows[0][level]}
    return s

def report(rows):
    return {k:aggregate(g) for k,g in [('all',rows),('normal_gap',[r for r in rows if not r['gap']]),
        ('floating',[r for r in rows if r['gap']]),('filtered',[r for r in rows if not r['gap'] and r['gt']['maximum']<=1])]}

def execute(out,ranges,fn,files,workers,summary=report):
    cfg=source()
    plan=list(jobs(cfg,ranges))
    code={p.name:digest(p) for p in files}
    manifest=dict(prior=META,split=cfg['split'],params=cfg['params'],code=code,ranges=ranges,
                  workers=workers,levels=[0,4,6],seed=802,sample=17,inputs=[z[-1] for z in plan])
    with (out/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(out/'manifest.json',manifest)
        groups={t:[] for t,_,_ in ranges}
        for t in groups:(out/t).mkdir()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for n,(tag,i,r) in enumerate(pool.map(fn,plan),1):
                guard()
                save(out/tag/f'{i:04}.json',r)
                groups[tag].append(r)
                save(out/'progress.json',dict(stage=tag,n=len(plan),within=len(groups[tag]),completed=n))
                if n==1 or n%8==0:print('checked',tag,n,flush=True)
        assert code=={p.name:digest(p) for p in files} and cfg==source()
        result={t:summary(g) for t,g in groups.items()}
        result['combined']=summary(sum(groups.values(),[]))
        save(out/'summary.json',result)
        save(out/'done.json',dict(n=len(plan),manifest=digest(out/'manifest.json'),summary=digest(out/'summary.json')))
        print('verified',len(plan),digest(out/'summary.json'),flush=True)

if __name__=='__main__':
    execute(OUT,RANGES,one,[Path(__file__),Path(ref.__file__)],4)
