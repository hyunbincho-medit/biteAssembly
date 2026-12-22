"""E061. Replay the post-E045 keep adapter, retain all other E045 outcomes."""
import time
import numpy as np
from .test_rim_panel_t017 import OUT as PANEL,generate,geometry,MODES as SECOND
from .test_rim_rescue_t017 import OUT as PREV,guard,write,read,seal,displacement
from .test_paired_veto_t017 import OUT as VETO,SOURCE,MODES,crop,candidates
from .check_rim_panel_t017 import check
from .check_rim_rescue_t017 import check as replay
from .selective_rim_t017 import predict

OUT = PREV.parent.parent/'E061'/'select1'


def inputs():
    for key,_,args in candidates():
        for mode in MODES:
            guard()
            path = mode+'/'+key+'.json'
            a,b = read(SOURCE/path),read(VETO/path)
            r = read(PREV/VETO.name/(mode+'-'+key+'.json')) if b['veto'] else None
            yield mode,key,crop(args,mode),a,b,r
    for key,_,args in generate():
        if args is None:
            continue
        for mode in SECOND:
            guard()
            z = read(PANEL/key/(mode+'.json'))
            yield mode,key,geometry(args,mode),z['base'],z['review'],z['rescue']


def evaluate(args,a,b,r):
    m = args[0]
    initial = a['geometry'][0]
    if a['action']!='keep':
        assert not b['veto'] and not r
        return dict(action='unchanged',after=a['after'],geometry=initial,seconds=0.)
    tick = time.monotonic()
    q,decision = predict(*args)
    elapsed = time.monotonic()-tick
    assert decision['review']=={k:v for k,v in b.items() if k not in ('final','geometry')}
    assert a['n']==decision['review']['n']
    after = displacement(m.up,q,np.eye(4))
    stats = m.evaluate(q)[0]
    if r:
        assert decision['info']==r['info'] and stats==r['result'] and after==r['after']
    else:
        assert np.array_equal(q,args[6]) and stats==initial and after==a['after']
    return dict(action=decision['action'],after=after,geometry=stats,seconds=elapsed)


def run():
    guard()
    assert replay() and check()
    assert seal(SOURCE)['sha256']=='7658b786f0f1e9de24bf9e6ca3a36e109adca37b56a5a4e4e0ef18e9cf11ba2e'
    assert seal(PANEL)['sha256']=='04e45349850a05366805d596e3837068aa6661a8b6bc985a721724ca8df1962b'
    OUT.mkdir(parents=True)
    for j,(mode,key,args,a,b,r) in enumerate(inputs(),1):
        guard()
        d = OUT/mode
        d.mkdir(exist_ok=True)
        write(d/(key+'.json'),evaluate(args,a,b,r))
        if j%15==0:
            print('saved',j)
    meta = seal(OUT)
    assert meta['n']==105
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
