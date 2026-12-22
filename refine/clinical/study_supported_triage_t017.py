"""E032. Compare a retry flag to low contact alone on sealed train outputs."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
import numpy as np
from .study_sparse_release_t017 import (ROOT, SOURCE, QUALITY, STAGES, config as previous,
                                        digest, read, save, require_resources, finish)
from .supported_triage_t017 import warning

OUT = ROOT/'E032/supported1'


def config():
    cfg = previous()
    code = {n:digest(Path(__file__).with_name(n+'.py')) for n in
            ('supported_triage_t017','study_supported_triage_t017','motion_guard','study_sparse_release_t017')}
    return dict(code=code,inputs=cfg,levels=[0,4,6],seed=17,bootstrap=2000)


def measure(rows):
    error,flag,weak,initial,lost,lost0 = np.asarray(rows).T
    failure = error>5
    s = dict(n=len(rows),mean=error.mean(),median=np.median(error),
             worse=int((error>initial).sum()),loss_up=int((lost>lost0).sum()),
             loss_down=int((lost<lost0).sum()))
    for k,mask in (('flag',flag==1),('weak',weak==1)):
        def rate(m):
            return float(failure[m].mean()) if m.any() else None
        s[k] = dict(alert=int(mask.sum()),tp=int((failure & mask).sum()),
                    fn=int((failure & ~mask).sum()),fp=int((~failure & mask).sum()),
                    flagged_rate=rate(mask),remaining_rate=rate(~mask))
    if failure.any() and (~failure).any():
        idx = np.random.default_rng(17).integers(0,len(rows),(2000,len(rows)))
        for label,m in (('sensitivity',failure),('fpr',~failure)):
            denom = m[idx].sum(1)
            hits = (m & (flag==1))[idx].sum(1)
            ok = denom>0
            s[label] = [float(flag[m].mean()),*np.percentile(hits[ok]/denom[ok],[2.5,97.5]).tolist()]
    return s


def summarize(tag,lo):
    groups = {k:[] for k in ('L0','L4','L6')}
    flags = []
    for i in range(lo,lo+1200):
        require_resources()
        name = f'{i:04}.json'
        saved = read(OUT/tag/name)
        assert saved['source']==digest(SOURCE/tag/name)
        row = read(SOURCE/tag/name)
        q = read(ROOT/'E014'/QUALITY[tag][0]/name)
        assert q['floating']==(q['gap']>.5)
        flags.append(q['floating'])
        for k,c,t,w in zip(groups,row['controls'],row['trials'],saved['warnings'],strict=True):
            assert int(k[1:])==c['level']==t['level'] and w!='invalid'
            a,b = c['initial'],t['result']
            groups[k].append((round(b['rmse'],10),w=='weak',w in ('weak','supported'),round(a['rmse'],10),
                              b['lost'],a['lost']))
    out = {}
    for k,g in groups.items():
        require_resources()
        out[k] = dict(all=measure(g))
        for label,val in (('le05',False),('gt05',True)):
            out[k][label] = measure([r for r,f in zip(g,flags) if f==val])
    return out


def passed(s):
    def rate(k):
        return s[k]['all']['flag']['alert']/1200
    v = s['L6']['all']
    return (v['flag']['tp']==v['weak']['tp'] and max(rate('L0'),rate('L4'))<=.15 and v['sensitivity'][0]>=.70
            and v['flag']['remaining_rate'] is not None and v['flag']['remaining_rate']<=.12)


def run():
    cfg = config()
    m = OUT/'manifest.json'
    assert not m.exists()
    save(m,cfg)
    meta = digest(m)
    print(datetime.now(),os.getpid(),meta,flush=True)
    stages = {}
    for tag,lo in STAGES:
        assert config()==cfg and digest(m)==meta
        d = OUT/tag
        d.mkdir()
        for n in range(1,1201):
            require_resources()
            name = f'{lo+n-1:04}.json'
            p = SOURCE/tag/name
            h = digest(p)
            row = read(p)
            warnings = [warning(np.array(c['initial']['pose']),np.array(t['result']['pose']),
                                t['result']['stats'])
                        for c,t in zip(row['controls'],row['trials'],strict=True)]
            save(d/name,dict(source=h,warnings=warnings))
            if n==1 or n%20==0:
                save(OUT/'progress.json',dict(stage=tag,within=n,n=2400,completed=lo-500+n))
            if n==1 or n%200==0:
                print(datetime.now(),tag,n,flush=True)
        s = summarize(tag,lo)
        ok = passed(s)
        finish(d,meta,1200,s,ok)
        stages[tag] = s
        print(datetime.now(),tag,ok,digest(d/'summary.json'),flush=True)
        if not ok:
            break
    finish(OUT,meta,len(stages)*1200,stages,ok)
    print(datetime.now(),'complete',tag,ok,flush=True)


if __name__=='__main__':
    with (OUT/'worker.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
