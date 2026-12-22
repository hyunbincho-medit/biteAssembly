"""E089. Compare rim witnesses across fixed poses. No choice using reference."""
from collections import Counter
import numpy as np
from .test_rim_cone_t017 import (OUT as SOURCE,replay,ROOT,guard,seal,read,write,inspect)
from .check_relieve_t017 import verify

OUT = ROOT/'E089/reference1'
REF = 'fdc955174d62ff464654712893cde5b51d13e09c84eb11d29d3370948855162c'


def check():
    src = verify(SOURCE,24,REF)
    rows = verify(OUT,24)
    assert rows.keys()==src.keys()
    for group in ('new_tilt','new_lateral'):
        counts = Counter()
        for path,row in rows.items():
            if path.parent.name!=group:
                continue
            for name,value in row.items():
                assert (value['depth']>.5)==bool(value['hits']) and value['hits']<=3*value['cells']
            old = src[path]['original']
            counts[tuple(bool(item['hits']) for item in
                    (row['base'],old,row['truth'],row['flip'],row['truth_flip']))] += 1
        print(group,'base selected truth flip truth_flip',dict(counts))


def run():
    guard()
    assert read(SOURCE/'done.json')==seal(SOURCE)==dict(n=24,sha256=REF)
    OUT.mkdir(parents=True)
    for tag,name,job,p,_,_,_,_ in replay():
        upper,(v,f) = job[2:4]
        row = {}
        for label,pose,faces in (('base',job[1],f),('truth',np.eye(4),f),
                                 ('flip',p,f[::-1]),('truth_flip',np.eye(4),f[::-1])):
            row[label] = inspect(upper,(v,faces),pose,guard)
        (OUT/tag).mkdir(exist_ok=True)
        write(OUT/tag/name,row)
    meta = seal(OUT)
    assert meta['n']==24
    write(OUT/'done.json',meta)
    check()


if __name__=='__main__' and __debug__:
    run()
