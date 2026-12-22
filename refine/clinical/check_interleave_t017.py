"""Validate E035 independently of proposal generation; emit aggregate counts only."""
from collections import Counter
import sys
import numpy as np
from .check_trials_t017 import angle
from .check_residual_t017 import geometry, flags_for, describe, sealed
from .study_moderate_t017 import read, digest, require_resources, selected, advance


def verify_stage(folder, prior, cfg, meta, tag, lo):
    require_resources()
    assert cfg==read(folder/'manifest.json') and digest(folder/'manifest.json')==meta
    d = folder/tag
    h = sealed(d,1200,meta)
    assert len(list(d.glob('[0-9]*.json')))==1200
    s = read(d/'summary.json')
    assert advance(s)==read(d/'done.json')['passed']
    pairs = selected(lo,lo+1200)
    rows = []
    failures = Counter()
    for i in range(lo,lo+1200):
        require_resources()
        ref,r = [read(root/tag/f'{i:04}.json') for root in (prior,folder)]
        assert ref['controls']==r['controls']
        for k,c,z,t in zip((0,4,6),r['controls'],ref['trials'],r['trials'],strict=True):
            assert c['level']==z['level']==t['level']==k
            assert z['retain']==t['retain'] and z['anchor']==t['anchor'] and z['result']==t['previous']
            a,b = c['initial']['stats'],t['previous']['stats']
            active = (z['anchor']['pose']==z['result']['pose'] and a['depth_mm']>=1.5
                      and a['suspected_mm2']>=10 and b['valid']>=100 and 0<=b['contact_mm2']<50)
            action = t['info']['action']
            assert active==(action!='unchanged')
            if action=='interleave':
                v = t['result']['stats']
                assert v['valid']>=b['valid'] and v['contact_mm2']>=100
                assert v['suspected_mm2']==v['depth_mm']==0 and 1<=t['info']['accepted']<=6
                assert angle(c['initial']['pose'],t['result']['pose'])<=12.0001
                geometry(i,pairs[i-lo],cfg['inputs'][i-500],c,t)
            else:
                assert action in ('unchanged','ambiguous','tie','rejected') and t['result']==z['result']
            if k==6 and active:
                failures[action,'entered'] += 1
                for key in ('previous','result'):
                    failures[action,key] += round(t[key]['rmse'],10)>5
        rows.append(r)
    for j,k in enumerate(('L0','L4','L6')):
        delta = [round(t['result']['rmse'],10)-round(t['previous']['rmse'],10)
                 for r in rows for t in [r['trials'][j]]]
        ci = np.percentile(np.random.default_rng(17).choice(delta,(2000,1200)).mean(1),[2.5,97.5])
        assert np.allclose(ci,s[k]['vs_anchor']['mean_ci'],atol=1e-12,rtol=0)
    describe(rows,s,flags_for(rows,lo))
    print(tag,h,advance(s),dict(failures),flush=True)
    if (folder/'exit').exists():
        assert (folder/'exit').read_text().strip()=='0'
        sealed(folder,read(folder/'progress.json')['completed'],meta)
        assert read(folder/'summary.json')[tag]==s


if __name__=='__main__':
    from .study_interleave_t017 import OUT, PRIOR, config
    for tag in sys.argv[2:]:
        verify_stage(OUT,PRIOR,config(),sys.argv[1],tag,dict(screen=500,repeat=1700)[tag])
