"""E055. Blind geometry classification on prior controls plus lift controls."""
import numpy as np
from .test_open_edge_t017 import OUT as BASE, MODES, observed, proposals, guard, seal, read, write
from .test_edge_reason_t017 import OUT as SOURCE
from .rim_t017 import classify

OUT = SOURCE.parent.parent/'E055'/'rim1'


def run():
    guard()
    assert seal(SOURCE)==read(SOURCE/'done.json')==dict(n=6,sha256='0a80e61242bfe6c902da324fa3aca6c2aa9975ccbf14e9000c1d6191cceba004')
    assert seal(BASE)==read(BASE/'done.json')==dict(n=18,sha256='a64b70091ad5d3a93e9926dca129b01ad822d98f9f571eaef6b59c8285815f32')
    OUT.mkdir(parents=True)
    for key,args,alt,ref in proposals():
        folder = OUT/key
        folder.mkdir()
        for mode in MODES:
            guard()
            m,_,_,lo,_,prior,_,stop = observed(args,mode)
            old = m.evaluate(prior)[2]
            valid = m.evaluate(alt)[2]
            lost = old&~valid
            explained = classify(m,lo,alt,lost,stop)
            assert not (explained&~lost).any()
            row = read(BASE/key/(mode+'.json'))
            assert lost.sum()==row['loss']
            # Pure vertical motion of previously observed contacts.
            q = alt.copy()
            q[2,3] += 3.5
            lift = valid&~m.evaluate(q)[2]
            false = classify(m,lo,q,lift,stop)
            write(folder/(mode+'.json'),dict(loss=int(lost.sum()),allowed=int(explained.sum()),
                  lift=int(lift.sum()),false=int(false.sum())))
    meta = seal(OUT)
    assert meta['n']==18
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
