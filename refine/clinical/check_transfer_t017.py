"""Independent aggregate audit for E026. No data outside the fixed train blocks."""
from collections import Counter
import sys
import numpy as np
from .study_transfer_t017 import OUT,SOURCE,Q,config,parity_indices,passed
from .check_updates_t017 import check_scores,read,guard,digest
from .check_strata_t017 import sealed

META = '96fe4df53e3ec997bd267fbc5c3b84368eec21af15cb13c3271780dddd0a71d3'


def check(group,s):
    for field in ('initial','baseline','anchor'):
        pairs = [(r[field],r['result']) for r in group]
        z = s[field]
        check_scores(pairs,z)
        assert z['pen_up']==sum(y['stats']['suspected_mm2']>x['stats']['suspected_mm2'] for x,y in pairs)
        a,b = np.round(np.array([[x['rmse'],y['rmse']] for x,y in pairs]),10).T
        idx = np.random.default_rng(17).integers(len(group),size=(2000,len(group)))
        ci = np.percentile((b-a)[idx].mean(1),[2.5,97.5])
        assert np.allclose(z['mean_ci'],ci,rtol=0,atol=1e-12)


def audit(tag):
    assert digest(OUT/'manifest.json')==META and config()==read(OUT/'manifest.json')
    d = OUT/tag
    ids = parity_indices() if tag=='parity' else dict(pilot=range(500,600),repeat=range(600,900))[tag]
    assert len(list(d.glob('[0-9]*.json')))==len(ids)
    h = sealed(d,len(ids),META)
    s = read(d/'summary.json')
    assert read(d/'done.json')['passed']==(tag=='parity' or passed(s))
    if (OUT/'exit').exists():
        assert (OUT/'exit').read_text().strip()=='0'
        sealed(OUT,read(OUT/'progress.json')['completed'],META)
        assert s==read(OUT/'summary.json')[tag]
    groups = {k:[] for k in s}
    flags = []
    for i in ids:
        guard()
        name = f'{i:04}.json'
        r = read(d/name)
        if tag=='parity':
            old = read(SOURCE/'screen'/name)
            b = dict(old['controls'][2],anchor=old['trials'][2]['anchor'],result=old['trials'][2]['result'])
            for k in ('baseline','initial','anchor','result'):
                assert b[k]==r['trials']['L6'][k]
        else:
            flags.append(read(Q/name)['gap']>.5)
        assert set(s)==set(r['trials'])
        for k,g in groups.items():
            t = r['trials'][k]
            x,y = t['anchor'],t['result']
            if t['info']['action'] not in ('moderate','recapture','tangent'):
                assert x==y
            else:
                assert y['stats']['depth_mm']<=x['stats']['depth_mm']
                assert y['stats']['suspected_mm2']<=x['stats']['suspected_mm2']
            g.append(t)
    print(tag,h,read(d/'done.json')['passed'])
    for k,g in groups.items():
        assert Counter(t['info']['action'] for t in g)==s[k]['actions']
        check(g,s[k])
        if tag=='parity':
            print('parity',len(ids))
            continue
        for label,flag in (('gt05',True),('le05',False)):
            part = [t for t,f in zip(g,flags,strict=True) if f==flag]
            if part:
                check(part,s[k][label])
                if len(part)>=5:
                    v = s[k][label]['initial']
                    print(k,label,len(part),round(v['after']['mean'],6),v['worse'],v['loss_up'],v['loss_down'])
        for ref in ('baseline','anchor'):
            z = s[k][ref]
            print(k,ref,round(z['before']['mean'],6),round(z['after']['mean'],6),
                  round(z['after']['median'],6),z['before']['over5'],z['after']['over5'],
                  *[z[v] for v in ('new5','rescued5','ge1','loss_up','loss_down','pen_up')],
                  [round(x,6) for x in z['mean_ci']])
        print(k,'seconds',*[round(x,4) for x in s[k]['with_build']])


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
