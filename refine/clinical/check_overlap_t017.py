"""Independent paired-support checks on E048 decisions and full-arm outcomes."""
from collections import Counter
import numpy as np
from .test_overlap_t017 import OUT,guard,seal,pairs,read,MODES
from .check_partial_t017 import summary


def verify_info(row,info):
    if row['action']!='replace':
        assert info==dict(action=row['action'],after=row['after'])
        return
    wins = {'target':True,'winner':True}
    assert len(info['shared'])==2
    for j,rec in enumerate(info['shared']):
        assert 0<=rec['n']<=row['n']-512*j
        stats = row['stats' if j==0 else 'remaining']
        for name,index in [('target',0),('winner',row['index'])]:
            s = rec[name]
            assert s['valid']==stats[index]['valid']>=rec['n']
            assert 0<=s['contact']<=stats[index]['contact']
            assert 0<=s['deep']<=stats[index]['deep'] and 0<=s['score']<=1.000001
            other = rec['target' if index else 'winner']
            wins[name] &= (rec['n']>=50 and s['contact']>=18 and s['deep']==0 and
                           s['score']*.98>other['score'])
    action,key = ('replace','after') if wins['winner'] else (
        ('keep','new') if wins['target'] else ('rollback','old'))
    assert action==info['action'] and info['after']==row[key]


def verify():
    guard()
    meta = seal(OUT)
    assert meta==read(OUT/'done.json') and meta['n']==155
    print(meta)
    rows = {}
    for mode,key,ref,r in pairs():
        rows[mode,key] = r
        rows['full',key] = ref
    assert len(rows)==155
    ok = True
    for tag in ('full',*MODES):
        guard()
        actions = Counter()
        vals = []
        margins = []
        for (mode,key),r in rows.items():
            if mode!=tag:
                continue
            info = read(OUT/mode/(key+'.json'))
            verify_info(r,info)
            vals.append((r['old'],r['after'],info['after']))
            if r['action']=='replace':
                actions[info['action']]+=1
                margins.append(round(info['shared'][0]['winner']['score']-info['shared'][0]['target']['score'],4))
        a,b,z = np.array(vals).T
        s = summary(a,z,b)
        delta = float(np.mean(z-b))
        print(tag,actions,s,'delta',round(delta,6),'paired score gaps',sorted(margins))
        ok &= delta<=0 and s['new']==s['worse']==s['lost']==0 and (tag!='target' or delta<0)
    print('advance',ok)
    return ok


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    verify()
