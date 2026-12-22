"""Audit E019 fresh blocks against E014 and sealed E020 repeat, train only."""
from collections import Counter, defaultdict
from statistics import fmean, median
from .check_strong_t017 import verify_action, ANCHOR, BASE, check_scores, guard, read, digest
from .check_strata_t017 import sealed, stats
from .check_bounded_t017 import OUT as BOUND, META as BM

OUT = BASE/'E019/fresh1'
META = '1c80522d7ebfb478017bad49a4aa5957178753002cd6063ba34ab122ec830662'
Q = BASE/'E014/quality3'


def compare(rows,summary):
    for j,k in enumerate(('L0','L4','L6')):
        s = summary[k]
        pairs = [(r['controls'][j],r['trials'][j]) for r in rows]
        assert Counter(t['info']['action'] for c,t in pairs)==s['actions']
        for label in ('anchor','initial','baseline','retain'):
            check_scores([((t['previous'] if label=='anchor' else t[label] if label=='retain'
                            else c[label]),t['result']) for c,t in pairs],s['vs_'+label])


def describe(rows,summary,flags):
    compare(rows,summary)
    for j,k in enumerate(('L0','L4','L6')):
        s = summary[k]
        p = s['vs_anchor']
        print(k,s['actions'],round(p['before']['mean'],6),round(p['after']['mean'],6),
              round(p['after']['median'],6),p['before']['over5'],p['after']['over5'],
              s['vs_initial']['ge1'],[round(x,6) for x in p['mean_ci']],
              *[p[key] for key in ('better','worse','ge1','new5','rescued5','loss_up','loss_down')])
        for flag in (False,True):
            part = [(r['controls'][j],r['trials'][j]) for r,f in zip(rows,flags,strict=True) if f==flag]
            if len(part)>=5:
                print('gt05' if flag else 'le05',len(part),round(fmean(t['previous']['rmse'] for c,t in part),6),
                      *stats([(t['result'],c['initial'],c['baseline']) for c,t in part]))


def audit():
    guard()
    assert (OUT/'exit').read_text().strip()=='0' and digest(OUT/'manifest.json')==META
    assert sealed(OUT,1200,META)=='4fec599f09708cb1812472d26a4bf52f8e7068950f4d531e309396db7c94b5bf'
    assert (Q/'exit').read_text().strip()=='0'
    sealed(Q,1200,digest(Q/'manifest.json'))
    assert digest(BOUND/'manifest.json')==BM
    sealed(BOUND/'repeat',1200,BM)
    cfg = read(OUT/'manifest.json')
    assert cfg['inputs']==read(BOUND/'manifest.json')['inputs'][1200:2400]==read(Q/'manifest.json')['inputs']
    rows,flags,groups = [],[],defaultdict(list)
    for b in range(3):
        path = OUT/f'fresh{b+1}'
        sealed(path,400,META)
        assert len(list(path.glob('[0-9]*.json')))==400
        for i in range(1700+400*b,2100+400*b):
            guard()
            name = f'{i:04}.json'
            ref,row,other,q = [read(d/name) for d in (ANCHOR/path.name,path,BOUND/'repeat',Q)]
            assert row['controls']==ref['controls']==other['controls']
            assert q['floating']==(q['gap']>.5)
            for k,c,t,a,o in zip((0,4,6),row['controls'],row['trials'],ref['trials'],other['trials'],strict=True):
                assert k==c['level']==t['level']==a['level']==o['level']
                old = a['result']
                assert o['previous']==old and t['retain']==a['retain']
                assert q['trials'][f'L{k}']['e014']==[round(old['rmse'],10),old['lost']]
                act = t['info']['action']
                if act=='weak':
                    # E019 fresh saved the fallback only, unlike E018 pilot.
                    assert 0<=t['info']['motion']<=8 and 1<=t['info']['accepted']<=6
                    verify_action(dict(t,info=dict(action='rejected')),c,old)
                else:
                    verify_action(t,c,old)
                if act=='tangent':
                    assert t['result']['stats']['contact_mm2']>=100
                assert act=='unchanged' or o['info']['action']=='unchanged'
                if k==6:
                    if act=='unchanged':
                        a0,x = c['initial']['stats'],old['stats']
                        act = ('sparse' if x['valid']<100 else 'contact' if x['contact_mm2']>=50
                               else 'shallow' if a0['depth_mm']<1.5 else 'small')
                    groups[act].append((old,t['result'],t['seconds']))
            rows.append(row)
            flags.append(q['floating'])
        compare(rows[-400:],read(path/'summary.json'))
    describe(rows,read(OUT/'summary.json'),flags)
    for k,part in sorted(groups.items()):
        if len(part)>=5:
            print(k,len(part),sum(round(y['rmse'],10)>5 for _,y,_ in part),
                  round(median(y['rmse'] for _,y,_ in part),4),round(median(t for _,_,t in part),4))
    print('mean L6 seconds',round(fmean(row['trials'][2]['seconds'] for row in rows),5))


if __name__=='__main__':
    audit()
