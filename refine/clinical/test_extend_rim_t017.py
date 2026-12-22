"""E060. Recheck phase misses only, preserving all prior outcomes."""
from .test_rim_rescue_t017 import cases,OUT as PREV,read,write,seal,guard,trial
from .test_rim_panel_t017 import OUT as PANEL
from .check_rim_panel_t017 import check
from .check_rim_rescue_t017 import check as replay
from .extend_rim_t017 import extend

OUT = PREV.parent.parent/'E060'/'extend1'


def evaluate_case(args,t):
    _,_,upper,lower,i,prior,pose,stop = args
    info = extend(upper,lower,i,prior,pose,stop,t['trials'])
    r = trial(args,t['trials']+info['extra'])
    assert r['old']==t['final'] and r['before']==t['geometry']
    return dict(search=info,rescue=r)


def run():
    guard()
    assert replay() and check()
    assert seal(PANEL)['sha256']=='04e45349850a05366805d596e3837068aa6661a8b6bc985a721724ca8df1962b'
    OUT.mkdir(parents=True)
    for group,key,t,args in cases():
        guard()
        previous = read(PREV/group/(key+'.json'))
        if previous['info']['reason']=='single':
            (OUT/group).mkdir(exist_ok=True)
            write(OUT/group/(key+'.json'),evaluate_case(args,t))
    meta = seal(OUT)
    assert meta['n']==1
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
