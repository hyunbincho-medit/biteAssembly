"""Read-only verification of completed E017 blocks or their pooled replication."""
from collections import Counter
import sys
from .check_updates_t017 import BASE, changes, check_scores, digest, guard, read, ANCHOR

OUT = BASE/'E017/dense1'
HASH = '8f3ae2edce5c50b27407b3aa8072b795547bb9c0b4867b26065ade45f9084732'
BLOCKS = {'screen':(500,1700),'fresh1':(1700,2100),'fresh2':(2100,2500)}


def audit(tag):
    guard()
    assert digest(OUT/'manifest.json')==HASH
    pooled = tag=='replication'
    stages = ['fresh1','fresh2'] if pooled else [tag]
    groups = [[],[],[]]
    for block in stages:
        path = OUT/block
        done = read(path/'done.json')
        lo,hi = BLOCKS[block]
        assert done['manifest']==HASH and done['summary']==digest(path/'summary.json')
        assert done['n']==hi-lo==len(list(path.glob('[0-9][0-9][0-9][0-9].json')))
        for i in range(lo,hi):
            guard()
            name = f'{i:04}.json'
            row = read(path/name)
            original = read(ANCHOR/block/name)
            assert original['controls']==row['controls']
            if block=='screen':
                old = read(BASE/'E016/screen1'/name)
            for j,(t,c,x,l) in enumerate(zip(row['trials'],row['controls'],original['trials'],
                                             (0,4,6),strict=True)):
                assert t['level']==c['level']==x['level']==l
                changes(t,c['initial'],x['result'],True)
                if t['info']['action']=='relax':
                    assert t['result']['stats']['contact_mm2']>=100
                if block=='screen':
                    prior = old['trials'][j]
                    keep = prior['info']['action']=='relax' and prior['result']['stats']['contact_mm2']>=100
                    assert t['result']==(prior['result'] if keep else x['result'])
                groups[j].append((c,t))
    if pooled or (OUT/'exit').exists():
        assert (OUT/'exit').read_text().strip()=='0'
        overall = read(OUT/'done.json')
        assert overall['manifest']==HASH and overall['summary']==digest(OUT/'summary.json')
        summary = read(OUT/'summary.json')[tag]
        if pooled:
            assert overall['n']==2000
            done = overall
        else:
            assert read(path/'summary.json')==summary
    else:
        summary = read(path/'summary.json')
    print(tag,done['summary'],done['passed'])
    for key,rows in zip(('L0','L4','L6'),groups):
        s = summary[key]
        assert Counter(t['info']['action'] for c,t in rows)==s['actions']
        for k in ('initial','baseline','anchor'):
            check_scores([(c[k] if k!='anchor' else t['previous'],t['result']) for c,t in rows],
                         s['vs_'+k])
        p = s['vs_anchor']
        print(key,s['actions'],round(p['before']['mean'],6),round(p['after']['mean'],6),
              round(p['after']['median'],6),p['after']['over5'],s['vs_initial']['ge1'],
              [round(x,6) for x in p['mean_ci']],
              *[p[k] for k in ('better','worse','new5','rescued5','loss_up','loss_down')])


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
