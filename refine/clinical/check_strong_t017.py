"""Independent arithmetic audit of completed E019 train blocks only."""
from collections import Counter
from math import isfinite
from statistics import fmean
import sys
from .check_updates_t017 import ANCHOR,BASE,angle,check_scores,guard,read,digest
from .check_strata_t017 import stats

OUT = BASE/'E019/strong1'
META = 'd32287f2d63cb6047fb4899c91f4ee10b2441999beff796dbbf90c473c9af432'


def verify_action(t,c,old):
    a,b = c['initial']['stats'],old['stats']
    y = t['result']
    info = t['info']
    active = a['depth_mm']>=1.5 and a['suspected_mm2']>=10 and b['valid']>=100 and b['contact_mm2']<50
    assert active==(info['action']!='unchanged')
    assert t['previous']==old
    if info['action']!='tangent':
        assert info['action'] in ('unchanged','rejected','tie','ambiguous') and y==old
        return
    x = y['stats']
    assert 1<=info['accepted']<=6 and info['motion']<=8
    assert abs(y['rmse']-c['initial']['rmse'])<=info['motion']+1e-7
    assert angle(c['initial']['pose'],y['pose'])<=12.0001
    assert x['valid']>=b['valid'] and x['contact_mm2']>=max(50,1.5*b['contact_mm2'])
    assert x['depth_mm']<=b['depth_mm'] and x['suspected_mm2']<=b['suspected_mm2']


def audit(tag):
    guard()
    lo,hi = dict(pilot=(500,900),repeat=(900,1700))[tag]
    path = OUT/tag
    assert digest(OUT/'manifest.json')==META
    done = read(path/'done.json')
    assert done['manifest']==META and done['summary']==digest(path/'summary.json')
    assert done['n']==hi-lo==len(list(path.glob('[0-9][0-9][0-9][0-9].json')))
    summary = read(path/'summary.json')
    if (OUT/'exit').exists():
        assert (OUT/'exit').read_text().strip()=='0'
        root = read(OUT/'done.json')
        assert root['manifest']==META and root['summary']==digest(OUT/'summary.json')
        assert summary==read(OUT/'summary.json')[tag]
    quality = BASE/'E014/quality2'
    assert digest(quality/'summary.json')=='b3b884c71082c5a8e29f97d4d13b8bd9b55477fe068590aa377dc67aba9297d2'
    groups = [[],[],[]]
    raw = BASE/'E018/tangent1/pilot' if tag=='pilot' else path/'raw'
    if tag=='pilot':
        assert digest(raw/'summary.json')=='8a0c5f3257a81038afb91f6a8124281ca7cf0d9e70357fe562a9fc08a5e13f3e'
    elapsed = []
    for i in range(lo,hi):
        guard()
        name = f'{i:04}.json'
        row = read(path/name)
        prior = read(ANCHOR/'screen'/name)
        search = read(raw/name)
        assert row['controls']==search['controls']
        assert row['controls']==prior['controls']
        q = read(quality/name)
        assert isfinite(q['gap']) and (q['gap']>.5)==q['floating']
        for j,(c,t,o,l) in enumerate(zip(row['controls'],row['trials'],prior['trials'],(0,4,6),strict=True)):
            assert c['level']==t['level']==o['level']==l
            assert q['trials'][f'L{l}']['e014']==[round(o['result']['rmse'],10),o['result']['lost']]
            candidate = search['trials'][j]
            verify_action(candidate,c,o['result'])
            if candidate['info']['action']=='tangent':
                elapsed.append(candidate['seconds'])
            weak = (candidate['info']['action']=='tangent' and
                    candidate['result']['stats']['contact_mm2']<100)
            assert t['previous']==candidate['previous']
            assert t['result']==(o['result'] if weak else candidate['result'])
            assert t['info']==(dict(candidate['info'],action='weak') if weak else candidate['info'])
            groups[j].append((c,t,q['floating']))
    print(tag,done['summary'],done['passed'])
    if elapsed:
        from statistics import median
        print('search selected seconds median',round(median(elapsed),4))
    for key,rows in zip(('L0','L4','L6'),groups):
        s = summary[key]
        assert s['actions']==Counter(t['info']['action'] for c,t,q in rows)
        for k in ('initial','baseline','anchor'):
            check_scores([(c[k] if k!='anchor' else t['previous'],t['result']) for c,t,q in rows],
                         s['vs_'+k])
        p = s['vs_anchor']
        print(key,s['actions'],round(p['before']['mean'],6),round(p['after']['mean'],6),
              round(p['after']['median'],6),p['after']['over5'],s['vs_initial']['ge1'],
              [round(x,6) for x in p['mean_ci']],
              *[p[k] for k in ('better','worse','ge1','new5','rescued5','loss_up','loss_down')])
        for flag in (False,True):
            part = [(c,t) for c,t,q in rows if q==flag]
            if len(part)>=5:
                print(key,'gt05' if flag else 'le05',len(part),
                      round(fmean(t['previous']['rmse'] for c,t in part),5),
                      *stats([(t['result'],c['initial'],c['baseline']) for c,t in part]))


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
