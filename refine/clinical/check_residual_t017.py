"""Audit E033 routing, saved controls, movement, contact and paired outcomes."""
import sys
import numpy as np
from bitedata.refine import apply
from .check_trials_t017 import angle
from .check_route_t017 import flags_for,describe
from .check_strata_t017 import sealed
from .motion_guard import rigid
from .study_residual_t017 import (OUT, PRIOR, read, config, digest, advance, require_resources,
                                  selected, load, Measure, rms)

META = '1bdad2d60fa572fded44a0eb11effbdf25aa522576d3264cf70c2390b885e1b6'


def verify(c,ref,t):
    assert ref['anchor']==t['anchor'] and ref['result']==t['previous']
    assert ref['retain']==t['retain']
    a,b = c['initial']['stats'],ref['result']['stats']
    active = (a['depth_mm']>=1.5 and a['suspected_mm2']>=10 and b['valid']>=100
              and 50<=b['contact_mm2']<75 and b['suspected_mm2']>0 and b['depth_mm']>0)
    action = t['info']['action']
    assert active==(action!='unchanged')
    if action!='clear':
        assert action in ('rejected','ambiguous','tie','weak','unchanged','residual')
        assert t['result']==ref['result']
        return False
    s = t['result']['stats']
    assert s['contact_mm2']>=max(100,1.5*b['contact_mm2']) and s['valid']>=b['valid']
    assert s['depth_mm']==s['suspected_mm2']==0
    assert angle(c['initial']['pose'],t['result']['pose'])<=12.0001
    return True


def geometry(i,pair,hashes,c,t):
    assert [digest(p) for p in pair]==hashes
    data = load(pair,i)
    mesh = Measure(data,i)
    a,b = np.array(c['initial']['pose']),np.array(t['result']['pose'])
    assert rigid(a) and rigid(b)
    shift = apply(b,mesh.up)-apply(a,mesh.up)
    assert np.sqrt(np.mean((shift**2).sum(1)))<=8+1e-9
    stats,mask,_ = mesh.evaluate(b)
    assert stats==t['result']['stats'] and mask.sum()>=18
    require_resources()
    u,v = data[-1]
    gt = np.linalg.solve(v,u)
    assert abs(rms(apply(b,mesh.up),apply(gt,mesh.up))-t['result']['rmse'])<1e-8
    gt_mask = mesh.evaluate(gt)[1]
    assert int((gt_mask & ~mask).sum())==t['result']['lost']


def audit(tag):
    cfg = config()
    assert cfg==read(OUT/'manifest.json') and digest(OUT/'manifest.json')==META
    lo = dict(screen=500,repeat=1700)[tag]
    d = OUT/tag
    h = sealed(d,1200,META)
    assert len(list(d.glob('[0-9]*.json')))==1200
    s = read(d/'summary.json')
    assert advance(s)==read(d/'done.json')['passed']
    if (OUT/'exit').exists():
        assert (OUT/'exit').read_text().strip()=='0'
        sealed(OUT,read(OUT/'progress.json')['completed'],META)
        assert read(OUT/'summary.json')[tag]==s
    rows = []
    pairs = selected(lo,lo+1200)
    for i in range(lo,lo+1200):
        require_resources()
        r,z = [read(p/f'{i:04}.json') for p in (PRIOR/tag,d)]
        assert r['controls']==z['controls']
        for k,c,b,t in zip((0,4,6),r['controls'],r['trials'],z['trials'],strict=True):
            assert k==c['level']==b['level']==t['level']
            if verify(c,b,t):
                geometry(i,pairs[i-lo],cfg['inputs'][i-500],c,t)
        rows.append(z)
    for j,k in enumerate(('L0','L4','L6')):
        delta = [round(t['result']['rmse'],10)-round(t['previous']['rmse'],10)
                 for r in rows for t in [r['trials'][j]]]
        ci = np.percentile(np.random.default_rng(17).choice(delta,(2000,len(rows))).mean(1),[2.5,97.5])
        assert np.allclose(ci,s[k]['vs_anchor']['mean_ci'],atol=1e-12,rtol=0)
    print(tag,h,advance(s))
    describe(rows,s,flags_for(rows,lo))


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
