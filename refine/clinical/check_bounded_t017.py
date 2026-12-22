"""Verify frozen E020 stage against original recapture and E014 controls."""
import sys
from collections import Counter
from .check_updates_t017 import BASE,ANCHOR,changes,check_scores,digest,read,guard
from .check_strata_t017 import stats

OUT = BASE/'E020/bounded1'
META = '8ceb3fdd3f7d1aae3967cf88b5d0d965afd0ccb629bc9c9fa51eba0cee57f47a'


def audit(tag):
    guard()
    assert digest(OUT/'manifest.json')==META
    d = OUT/tag
    lo,hi = dict(screen=(500,1700),repeat=(1700,2900),holdout=(2900,3411))[tag]
    done = read(d/'done.json')
    assert done['manifest']==META and done['summary']==digest(d/'summary.json')
    assert done['n']==hi-lo==len(list(d.glob('[0-9][0-9][0-9][0-9].json')))
    summary = read(d/'summary.json')
    if (OUT/'exit').exists():
        assert (OUT/'exit').read_text().strip()=='0'
        root = read(OUT/'done.json')
        assert root['manifest']==META and root['summary']==digest(OUT/'summary.json')
        assert summary==read(OUT/'summary.json')[tag]
    source = BASE/'E015/recapture1/screen' if tag=='screen' else d/'raw'
    quality = BASE/('E014/quality2' if tag=='screen' else 'E014/quality3')
    merge = tag!='holdout' and (quality/'exit').exists() and (quality/'exit').read_text().strip()=='0'
    if merge:
        assert read(quality/'done.json')['summary']==digest(quality/'summary.json')
    groups = [[],[],[]]
    for i in range(lo,hi):
        guard()
        name = f'{i:04}.json'
        path = ANCHOR/'screen' if i<1700 else ANCHOR/f'fresh{1+(i-1700)//400}'
        if tag=='holdout':
            path = d/'raw/anchor'
        a,b,c = [read(p/name) for p in (path,source,d)]
        assert a['controls']==b['controls']==c['controls']
        flag = None
        if merge:
            q = read(quality/name)
            flag = q['gap']>.5
            assert q['floating']==flag
        for j,(x,y,z,control,k) in enumerate(zip(a['trials'],b['trials'],c['trials'],
                                                  c['controls'],(0,4,6),strict=True)):
            assert x['level']==y['level']==z['level']==control['level']==k
            assert z['previous']==x['result']
            changes(y,control['initial'],x['result'],False)
            limit = y['info']['action']=='recapture' and y['info']['motion']>6
            assert z['result']==(x['result'] if limit else y['result'])
            assert z['info']==(dict(y['info'],action='bounded') if limit else y['info'])
            if merge:
                assert q['trials'][f'L{k}']['e014']==[round(x['result']['rmse'],10),x['result']['lost']]
            groups[j].append((control,z,flag))
    print(tag,done['summary'],done['passed'])
    for key,rows in zip(('L0','L4','L6'),groups):
        s = summary[key]
        assert s['actions']==Counter(t['info']['action'] for c,t,f in rows)
        for k in ('initial','baseline','anchor'):
            check_scores([(c[k] if k!='anchor' else t['previous'],t['result']) for c,t,f in rows],
                         s['vs_'+k])
        p = s['vs_anchor']
        print(key,s['actions'],round(p['before']['mean'],6),round(p['after']['mean'],6),
              round(p['after']['median'],6),p['after']['over5'],s['vs_initial']['ge1'],
              [round(x,6) for x in p['mean_ci']],
              *[p[k] for k in ('better','worse','new5','rescued5','loss_up','loss_down')])
        for flag in (False,True):
            group = [(t['result'],c['initial'],c['baseline']) for c,t,f in rows if f==flag]
            if len(group)>=5:
                print(key,'gt05' if flag else 'le05',len(group),*stats(group))


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
