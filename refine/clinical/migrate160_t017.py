"""Cross-check the dedicated 160 workspace against archived T-017 evidence."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from . import pilot, preflight160_t017 as pf
from .study_motion import require_resources
from .study_residual_t017 import read, digest
from . import study_interleave_t017 as exp, queue_normal_rank_t017 as nxt

def validate():
    pf.guard()
    m=Path('../migration')
    for name in ('training_sets.csv','base_cut_params.csv'):
        path=Path('data/eda_out/clean_all')/name
        assert digest(path)==digest(m/path)
    p=pf.ROOT/'E001'
    source=read(p/'audit1/manifest.json')
    with pilot.lock(), redirect_stdout(io.StringIO()):
        rows=pilot.run('E001','audit160',pilot.check)
    target=read(p/'audit160/manifest.json')
    for k in ('split','sets','inputs','levels','setting','seed','n'):
        assert source[k]==target[k]
    for i,r in enumerate(rows):
        ref=read(p/'audit1'/f'{i:04}.json')
        assert r['passed'] and r['invariant'] and abs(r['after']-ref['after'])<=1e-5
    print('baseline and GT invariance',len(rows),flush=True)
    before=pf.snapshot()
    cfg=exp.config()
    assert cfg['workers']==2 and len(cfg['inputs'])==2400
    for name,h in nxt.CODE.items():
        assert digest(Path(__file__).with_name(name))==h
    for key,result in before.items():
        for tag in result['marks']:
            pf.guard()
            with redirect_stdout(io.StringIO()):
                pf.validate(key,tag)
            print('passed',key,tag,flush=True)
    require_resources()
    assert cfg==exp.config() and before==pf.snapshot()
    print('preflight verified',before[pf.RESUME]['summary'],flush=True)

if __name__=='__main__':
    validate()
