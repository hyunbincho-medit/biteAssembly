"""Read-only checks of frozen train-only E015 and E016 postprocessing."""
from collections import Counter
from math import dist, isclose, isfinite
from statistics import fmean, median
import sys
from .check_trials_t017 import BASE, digest, guard, read, angle

ANCHOR = BASE/'E014/anchor1'
SOURCE = '06a98cc304ada6496585839543b55b4760f53b4b33f821bc18b2f7ee532d6d0a'


def changes(trial, initial, previous, relax):
    result, info = trial['result'], trial['info']
    old, cur = previous['stats'], result['stats']
    first = initial['stats']
    assert trial['previous']==previous
    action = info['action']
    if relax:
        active = (first['valid']<100 and first['contact_mm2']==first['suspected_mm2']==0
                  and old['contact_mm2']>=100)
    else:
        active = all(t['valid']<100 and t['contact_mm2']<=5 for t in (first,old))
    assert active == (action!='unchanged')
    if action!=('relax' if relax else 'recapture'):
        assert result==previous
        return
    assert cur['depth_mm']<=old['depth_mm'] and cur['suspected_mm2']<=old['suspected_mm2']
    a,b = previous['pose'],result['pose']
    if relax:
        assert all(x[:3]==y[:3] for x,y in zip(a,b))
        step = dist([x[3] for x in a],[x[3] for x in b])
        assert info['step'] in (.3,.15,.075) and isclose(step,info['step'],abs_tol=1e-10)
        assert info['overlap']>=.5 and info['motion']<=4 and cur['contact_mm2']>=50
        assert abs(result['rmse']-previous['rmse'])<=step+1e-8
    else:
        assert angle(initial['pose'],b)<=12+1e-7 and info['motion']<=8
        assert cur['contact_mm2']>5 and cur['valid']>=100


def check_scores(pairs, score):
    a,b = [[round(x[k]['rmse'],10) for x in pairs] for k in (0,1)]
    for tag,values in (('before',a),('after',b)):
        assert all(map(isfinite,values))
        assert abs(fmean(values)-score[tag]['mean'])<1e-10
        assert abs(median(values)-score[tag]['median'])<1e-10
        assert sum(x>5 for x in values)==score[tag]['over5']
    dx = [round(y-x,10) for x,y in zip(a,b)]
    counts = dict(better=sum(x<0 for x in dx),worse=sum(x>0 for x in dx),
                  ge05=sum(x>=.5 for x in dx),ge1=sum(x>=1 for x in dx),
                  new5=sum(x<=5<y for x,y in zip(a,b)),rescued5=sum(y<=5<x for x,y in zip(a,b)))
    if 'loss_up' in score:
        counts.update(loss_up=sum(y['lost']>x['lost'] for x,y in pairs),
                      loss_down=sum(y['lost']<x['lost'] for x,y in pairs))
    assert all(score[key]==n for key,n in counts.items())


def audit(tag):
    guard()
    relax = tag in ('screen1','fresh1')
    root = BASE/'E016'/tag if relax else BASE/'E015/recapture1'
    path = root if relax else root/tag
    assert (root/'exit').read_text().strip()=='0'
    assert digest(ANCHOR/'manifest.json')==SOURCE==read(root/'manifest.json')['source']
    meta = digest(root/'manifest.json')
    for p in (root,path):
        done = read(p/'done.json')
        assert done['manifest']==meta and done['summary']==digest(p/'summary.json')
    start,n = dict(screen1=(500,1200),fresh1=(1700,1200),screen=(500,1200),
                   repeat=(1700,1200),holdout=(2900,511))[tag]
    assert done['n']==len(list(path.glob('[0-9][0-9][0-9][0-9].json')))==n
    summary = read(path/'summary.json')
    if not relax:
        assert summary==read(root/'summary.json')[tag]
    groups = [[],[],[]]
    for i in range(start,start+n):
        guard()
        name = f'{i:04}.json'
        row = read(path/name)
        source = ANCHOR/'screen' if i<1700 else ANCHOR/f'fresh{1+(i-1700)//400}'
        if i>=2900:
            source = path/'anchor'
        reference = read(source/name)
        assert reference['controls']==row['controls']
        for j,(level,trial,control,ref) in enumerate(zip((0,4,6),row['trials'],row['controls'],
                                                        reference['trials'],strict=True)):
            assert trial['level']==control['level']==ref['level']==level
            changes(trial,control['initial'],ref['result'],relax)
            groups[j].append((trial,control))
    print(tag,meta,done['summary'],done['passed'])
    for key,rows in zip(('L0','L4','L6'),groups):
        s = summary[key]
        assert Counter(t['info']['action'] for t,c in rows)==s['actions']
        for label in ('baseline','initial','anchor'):
            check_scores([(t['previous'] if label=='anchor' else c[label],t['result']) for t,c in rows],
                         s['vs_'+label])
        p = s['vs_anchor']
        print(key,s['actions'],round(p['after']['mean'],6),round(p['after']['median'],6),
              p['after']['over5'],s['vs_initial']['ge1'],[round(x,6) for x in p['mean_ci']],
              *[p[k] for k in ('better','worse','new5','rescued5','loss_up','loss_down')])


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
