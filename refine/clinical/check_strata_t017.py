"""Read-only D-027 audit. Merge only sealed train predictions, never choose a pose."""
from math import isfinite
from statistics import fmean, median
import sys
from .check_trials_t017 import BASE,read,digest,guard

ANCHOR = BASE/'E014/anchor1'


def sealed(path,n,meta):
    done = read(path/'done.json')
    assert done['n']==n and done['manifest']==meta
    assert done['summary']==digest(path/'summary.json')
    return done['summary']


def stats(rows):
    y = [round(x['rmse'],10) for x,_,_ in rows]
    assert all(map(isfinite,y))
    result = [round(fmean(y),6),round(median(y),6),sum(v>5 for v in y)]
    for idx in (1,2):
        d = [round(v-round(row[idx]['rmse'],10),10) for row,v in zip(rows,y)]
        loss = [row[0]['lost']-row[idx]['lost'] for row in rows]
        result.extend((sum(x>0 for x in d),sum(x>=1 for x in d),
                       sum(x>0 for x in loss),sum(x<0 for x in loss)))
    return result


def audit(fresh=False):
    guard()
    q = BASE/('E014/quality3' if fresh else 'E014/quality2')
    assert (q/'exit').read_text().strip()=='0'
    assert 'legacy_match 8' in (q/'worker.log').read_text()
    cfg = read(q/'manifest.json')
    meta = digest(q/'manifest.json')
    sealed(q,1200,meta)
    assert cfg['seed']==0 and cfg['threshold']==.5
    assert digest(ANCHOR/'manifest.json')=='06a98cc304ada6496585839543b55b4760f53b4b33f821bc18b2f7ee532d6d0a'
    assert cfg['anchor']==sealed(ANCHOR if fresh else ANCHOR/'screen',1200,digest(ANCHOR/'manifest.json'))
    folders = {}
    if fresh:
        assert cfg['code']=='9615b6d4ab2e7ffba00bb78bc42305e77adca497a7f931779f0098bf50411169'
        for tag in ('fresh1','fresh2','fresh3'):
            assert cfg['checks'][tag]==sealed(ANCHOR/tag,400,digest(ANCHOR/'manifest.json'))
    else:
        assert meta=='19252f0cf7827d874ce6718d6e800b754c601810b42e678380023097e48a575a'
        folders = dict(e016=BASE/'E016/screen1',e017=BASE/'E017/dense1/screen')
        assert sealed(folders['e016'],1200,digest(folders['e016']/'manifest.json'))=='12795882089aaf013a8ed1545cc31bef0bb04801c6ece55bafbe86342247782b'
        assert sealed(folders['e017'],1200,digest(folders['e017'].parent/'manifest.json'))=='d36495da75eb11db3e74e5699a865df3d951440b0471427f7ec8fd88601c92ff'
    summary = read(q/'summary.json')
    groups = {}
    for i in range(1700 if fresh else 500,2900 if fresh else 1700):
        guard()
        name = f'{i:04}.json'
        row = read(q/name)
        assert isfinite(row['gap']) and row['gap']>=0 and row['floating']==(row['gap']>.5)
        label = 'gt05' if row['floating'] else 'le05'
        a = read(ANCHOR/(f'fresh{1+(i-1700)//400}' if fresh else 'screen')/name)
        extra = {k:read(p/name) for k,p in folders.items()}
        assert all(x['controls']==a['controls'] for x in extra.values())
        for j,k in enumerate(('L0','L4','L6')):
            c,t = a['controls'][j],a['trials'][j]
            methods = dict(initial=c['initial'],baseline=c['baseline'],e009=t['retain'],e014=t['result'])
            for m,v in methods.items():
                assert row['trials'][k][m]==[round(v['rmse'],10),v['lost']]
            for m,x in extra.items():
                assert x['trials'][j]['previous']==t['result']
                methods[m] = x['trials'][j]['result']
            for m,v in methods.items():
                groups.setdefault((label,k,m),[]).append((v,c['initial'],c['baseline']))
    for (label,k,m),rows in sorted(groups.items()):
        assert len(rows)==summary[label]['n']
        values = stats(rows)
        if m not in folders:
            original = summary[label]['levels'][k][m]
            assert values[:3]==[round(original['mean'],6),round(original['median'],6),original['over5']]
            assert values[3:]==[original['vs_'+control][field] for control in ('initial','baseline')
                                for field in ('worse','ge1','loss_up','loss_down')]
        if len(rows)>=5 and (m in folders or m=='e014'):
            print(label,k,m,len(rows),*values)
    print('verified',meta)


if __name__=='__main__':
    audit('fresh' in sys.argv)
