"""Rebuild exact masks only for accepted E025 poses, and check all summaries."""
import sys
import numpy as np
from .study_shield_t017 import (OUT,PRIOR,config,read,digest,require_resources,selected,
                                 Measure,load,apply,rms,passes)
from .check_route_t017 import flags_for,describe,sealed

META = '91a3d8bc24b903bad4947fae8b8b9c740e72af0bc837104470e19ac628760657'


def audit(tag):
    cfg = config()
    assert digest(OUT/'manifest.json')==META and cfg==read(OUT/'manifest.json')
    d = OUT/tag
    lo = dict(screen=500,repeat=1700)[tag]
    h = sealed(d,1200,META)
    s = read(d/'summary.json')
    assert passes(s)==read(d/'done.json')['passed']
    assert len(list(d.glob('[0-9]*.json')))==1200
    if (OUT/'exit').exists():
        assert (OUT/'exit').read_text().strip()=='0'
        sealed(OUT,read(OUT/'progress.json')['completed'],META)
        assert s==read(OUT/'summary.json')[tag]
    rows = []
    for i,pair in enumerate(selected(lo,lo+1200),lo):
        require_resources()
        a,b = [read(p/f'{i:04}.json') for p in (PRIOR/tag,d)]
        assert a['controls']==b['controls']
        mesh = None
        for k,c,old,t in zip((0,4,6),a['controls'],a['trials'],b['trials'],strict=True):
            assert k==c['level']==old['level']==t['level']
            assert old['result']==t['previous'] and old['previous']==t['anchor'] and old['retain']==t['retain']
            x,y = c['initial']['stats'],old['result']['stats']
            z,info = t['result'],t['info']
            active = x['valid']>=100 and min(x['contact_mm2'],y['contact_mm2'],y['suspected_mm2'])>0 and x['suspected_mm2']==0
            assert active==(info['action']!='unchanged')
            if info['action']!='shield':
                assert z==old['result']
                continue
            if mesh is None:
                assert [digest(p) for p in pair]==cfg['inputs'][i-500]
                data = load(pair,i)
                mesh = Measure(data,i)
                u,v = data[-1]
                gt = np.linalg.inv(v)@u
                truth = apply(gt,mesh.up)
                _,mask,_ = mesh.evaluate(gt)
            start,end = np.array(old['result']['pose']),np.array(z['pose'])
            before,old_mask,_ = mesh.evaluate(start)
            after,new_mask,_ = mesh.evaluate(end)
            assert before==y and after==z['stats'] and y['depth_mm']<=.74
            assert after['depth_mm']==after['suspected_mm2']==0 and after['valid']>=100
            assert old_mask.sum()==info['retained']>=18 and new_mask[old_mask].all()
            assert np.count_nonzero(mask & ~new_mask)==z['lost']<=old['result']['lost']
            p = apply(end,mesh.up)
            assert abs(rms(p,truth)-z['rmse'])<1e-8
            mx = np.linalg.norm(p-apply(start,mesh.up),axis=1).max()
            assert abs(mx-info['motion'])<1e-8 and mx<=.25000001
        rows.append(b)
    print(tag,h,passes(s))
    describe(rows,s,flags_for(rows,lo))


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
