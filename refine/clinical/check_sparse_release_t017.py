"""Independent selection, paired and quality audit of E030."""
import sys
import numpy as np
from .study_sparse_release_t017 import (OUT, SOURCE, QUALITY, ROOT, STAGES, config, digest,
                                       require_resources, read, sealed)
from .check_transfer_t017 import check

HASH = '18d0c9b73738d509b3994943fa8e8d3ea640c68769abe2ba6ed99ec29587f666'


def audit(tag):
    lo = dict(STAGES)[tag]
    path = OUT/tag
    assert digest(OUT/'manifest.json')==HASH and config()==read(OUT/'manifest.json')
    print(tag,sealed(path,1200,HASH))
    assert len(list(path.glob('[0-9]*.json')))==1200
    s = read(path/'summary.json')
    if (OUT/'exit').is_file():
        assert (OUT/'exit').read_text().strip()=='0'
        sealed(OUT,read(OUT/'progress.json')['completed'],HASH)
        assert s==read(OUT/'summary.json')[tag]
    groups = {k:[] for k in ('L0','L4','L6')}
    flags = []
    for i in range(lo,lo+1200):
        require_resources()
        name = f'{i:04}.json'
        p = read(path/name)
        assert digest(SOURCE/tag/name)==p['source']
        row = read(SOURCE/tag/name)
        flags.append(read(ROOT/'E014'/QUALITY[tag][0]/name)['gap']>.5)
        for k,c,t in zip(groups,row['controls'],row['trials'],strict=True):
            a,b,r,u = c['initial'],c['baseline'],t['result'],t['retain']
            assert int(k[1:])==c['level']==t['level']
            eligible = r['pose']==u['pose'] and r['pose'] not in (a['pose'],b['pose'])
            x,y = a['stats'],b['stats']
            use = eligible and x['contact_mm2']<=20 and 0<y['contact_mm2']<50 and not (
                y['depth_mm'] or y['suspected_mm2'])
            assert p['prefer_base'][k]==use
            groups[k].append(dict(initial=a,baseline=b,anchor=r,result=b if use else r,use=use))
    passed = True
    for k,g in groups.items():
        require_resources()
        v = s[k]['all']['anchor']
        d = v['after']['mean']-v['before']['mean']
        passed &= not (v['new5'] or v['ge05'] or v['pen_up'])
        passed &= (d<0 and v['rescued5']>0) if k=='L6' else d<=.0011
        if k!='L0':
            passed &= v['loss_up']<=v['loss_down']
        for label,f in (('all',None),('le05',False),('gt05',True)):
            rows = [t for t,z in zip(g,flags) if f is None or f==z]
            z = s[k][label]
            check(rows,z)
            x,y = z['initial'],z['anchor']
            print(k,label,len(rows),sum(t['use'] for t in rows),
                  round(y['before']['mean'],7),round(y['after']['mean'],7),
                  y['after']['over5'],x['worse'],x['loss_up'],x['loss_down'])
        print(k,'paired',*[v[t] for t in ('better','worse','new5','rescued5','loss_up','loss_down')],
              np.round(v['mean_ci'],7).tolist(),'base new',s[k]['all']['baseline']['new5'])
    assert passed==read(path/'done.json')['passed']
    print('passed',passed)


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
