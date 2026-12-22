"""Reconstruct notifications and audit paired outcomes from the two train blocks."""
import sys
from .study_supported_triage_t017 import OUT, STAGES, ROOT, QUALITY, SOURCE, read, config, digest, require_resources
from .check_strata_t017 import sealed
from .check_triage_t017 import check

META = 'bd444e5e91a575c5cccd5f67496e8545155129bb973569e0b9b760c08a99f91e'


def audit(tag):
    lo = dict(STAGES)[tag]
    assert digest(OUT/'manifest.json')==META and config()==read(OUT/'manifest.json')
    d = OUT/tag
    print(tag,sealed(d,1200,META))
    assert len(list(d.glob('[0-9]*.json')))==1200
    s = read(d/'summary.json')
    if (OUT/'exit').exists():
        assert (OUT/'exit').read_text().strip()=='0'
        print('overall',sealed(OUT,read(OUT/'progress.json')['completed'],META))
        assert s==read(OUT/'summary.json')[tag]
    groups = {k:[] for k in ('L0','L4','L6')}
    quality = []
    for i in range(lo,lo+1200):
        require_resources()
        name = f'{i:04}.json'
        row = read(SOURCE/tag/name)
        result = read(d/name)
        assert result['source']==digest(SOURCE/tag/name)
        quality.append(read(ROOT/'E014'/QUALITY[tag][0]/name)['gap']>.5)
        for k,c,t,label in zip(groups,row['controls'],row['trials'],result['warnings'],strict=True):
            a,b = c['initial'],t['result']
            weak = b['stats']['contact_mm2']<50
            suppress = (b['pose']==a['pose'] and b['stats']['valid']>99
                        and b['stats']['suspected_mm2']==0 and b['stats']['contact_mm2']>0)
            assert label==('clear' if not weak else 'supported' if suppress else 'weak')
            groups[k].append((round(a['rmse'],10),round(b['rmse'],10),a['lost'],b['lost'],weak and not suppress,weak))
    for k,g in groups.items():
        require_resources()
        print(k)
        check(g,s[k]['all'],'all')
        for label,f in (('le05',False),('gt05',True)):
            check([r for r,q in zip(g,quality) if q==f],s[k][label],label)
    v = s['L6']['all']['flag']
    ok = (v['tp']==s['L6']['all']['weak']['tp'] and all(s[k]['all']['flag']['alert']<=180 for k in ('L0','L4')) and
          v['tp']>=.7*(v['tp']+v['fn']) and v['alert']<1200 and v['fn']<=.12*(1200-v['alert']))
    assert ok==read(d/'done.json')['passed']
    print('pass',ok)


if __name__=='__main__':
    for tag in sys.argv[1:]:
        audit(tag)
