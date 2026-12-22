"""E092. Replay only discordant proposals and merge with unchanged arms."""
from unittest.mock import patch
from .test_rim_envelope_t017 import OUT as PREV,panel,ROOT,guard,write,seal,study
from .check_rim_envelope_t017 import verify
from .rim_fallback_t017 import propose,first

REF = 'c84c78a5da3b281ff680368cb4f4950eced86f73863b01e52f0e8ecb2daec4a7'
OUT = ROOT/'E092/fallback1'


def unit():
    guard()
    with patch.object(first,'propose') as base,patch.object(first,'possible') as veto:
        import sys
        with patch.object(sys.modules[propose.__module__],'translate') as alt:
            for action in ('fit','rim','sparse','limit','multiple','no_single','unsupported','forward','apex'):
                base.return_value = ({},action)
                assert propose(None,None,None,None,guard)==base.return_value
                assert not alt.called
            base.return_value = ({},'reverse')
            alt.return_value = ({'selected':1},'shift')
            veto.return_value = True
            assert propose(None,None,None,None,guard)==({},'rim')
            veto.return_value = False
            assert propose(None,None,None,None,guard)==alt.return_value


def eligible(row):
    return row['action']=='reverse' and row['control']['action'] in ('shift','quartile')


def run():
    unit()
    src = verify(PREV,216,REF)
    OUT.mkdir(parents=True)
    for tag,name,job,apex,seed,j in panel():
        guard()
        k = (OUT/tag/name).relative_to(OUT)
        if not eligible(src[k]):
            continue
        with patch.object(study,'propose',propose):
            row = study.trial(job,apex,seed,j)
        (OUT/tag).mkdir(exist_ok=True)
        write(OUT/tag/name,row)
    meta = seal(OUT)
    assert meta['n']==24
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__' and __debug__:
    run()
