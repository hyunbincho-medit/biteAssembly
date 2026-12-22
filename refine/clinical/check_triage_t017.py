"""Reconstruct notifications and audit paired outcomes from the two train blocks."""
import sys
import numpy as np
from .study_triage_t017 import OUT, STAGES, ROOT, QUALITY, SOURCE, read, config, digest, require_resources
from .check_strata_t017 import sealed

META = 'db67310c26c5da89e59ab3eb2c35aff85787f7a7f6aacc3cb4b889dfea1ae307'


def check(rows,s,label):
    a,b,l,m,flag,simple = np.array(rows).T
    assert s['n']==len(a) and abs(s['mean']-b.mean())<1e-10 and s['median']==np.median(b)
    assert s['worse']==sum(b>a) and s['loss_up']==sum(m>l) and s['loss_down']==sum(l>m)
    truth = b>5
    counts = []
    for name,w in (('weak',simple>0),('flag',flag>0)):
        v = s[name]
        assert v['alert']==sum(w) and v['tp']==sum(w&truth)
        assert v['fp']==sum(w&~truth) and v['fn']==sum(~w&truth)
        for k,z in (('flagged_rate',w),('remaining_rate',~w)):
            assert v[k]==(sum(z&truth)/sum(z) if sum(z) else None)
        counts.extend([int(sum(w)),int(sum(w&truth))])
    ci = []
    if truth.any() and not truth.all():
        idx = np.random.default_rng(17).choice(len(a),(2000,len(a)))
        for k,mask in (('sensitivity',truth),('fpr',~truth)):
            x = mask[idx].sum(1)
            y = (flag*mask)[idx].sum(1)
            r = [flag[mask].mean(),*np.percentile(y[x>0]/x[x>0],[2.5,97.5])]
            assert np.allclose(r,s[k],atol=1e-12,rtol=0)
            ci.extend(np.round(r,4).tolist())
    print(label,len(a),int(sum(truth)),*counts,round(s['mean'],5),s['worse'],s['loss_up'],s['loss_down'],
          ci if label=='all' else '')


def audit(tag):
    lo = dict(STAGES)[tag]
    assert digest(OUT/'manifest.json')==META and config()==read(OUT/'manifest.json')
    d = OUT/tag
    print(tag,sealed(d,1200,META))
    assert len(list(d.glob('[0-9]*.json')))==1200
    s = read(d/'summary.json')
    if (OUT/'exit').exists():
        assert (OUT/'exit').read_text().strip()=='0'
        print('overall',sealed(OUT,read(OUT/'progress.json')['completed'],META))
        assert s==read(OUT/'summary.json')[tag]
    groups = {k:[] for k in ('L0','L4','L6')}
    quality = []
    for i in range(lo,lo+1200):
        require_resources()
        name = f'{i:04}.json'
        row = read(SOURCE/tag/name)
        result = read(d/name)
        assert result['source']==digest(SOURCE/tag/name)
        quality.append(read(ROOT/'E014'/QUALITY[tag][0]/name)['gap']>.5)
        for k,c,t,label in zip(groups,row['controls'],row['trials'],result['warnings'],strict=True):
            a,b = c['initial'],t['result']
            weak = b['stats']['contact_mm2']<50
            pen = b['stats']['suspected_mm2']>=10
            assert label==('weak' if weak else 'penetration' if pen else 'clear')
            groups[k].append((round(a['rmse'],10),round(b['rmse'],10),a['lost'],b['lost'],weak or pen,weak))
    for k,g in groups.items():
        require_resources()
        print(k)
        check(g,s[k]['all'],'all')
        for label,f in (('le05',False),('gt05',True)):
            check([r for r,q in zip(g,quality) if q==f],s[k][label],label)
    v = s['L6']['all']['flag']
    ok = (all(s[k]['all']['flag']['alert']<=180 for k in ('L0','L4')) and
          v['tp']>=.7*(v['tp']+v['fn']) and v['alert']<1200 and v['fn']<=.12*(1200-v['alert']))
    assert ok==read(d/'done.json')['passed']
    print('pass',ok)


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
