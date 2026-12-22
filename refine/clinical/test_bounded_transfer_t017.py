"""E080. Exercise E079 with in-memory synthetic meshes and full two-layer sampling."""
from unittest.mock import patch
import numpy as np
from bitedata.refine import apply
from . import study_bounded_t017 as exp, pilot
from .test_guarded_relief_t017 import (OUT as SOURCE, guard, read, seal, write,
                                       cases, SHAPES, SITES, HEIGHTS, evaluate)
from .test_stage_gates_t017 import synthetic_row

OUT = SOURCE.parent.parent/'E080'/'dense1'


def trial(job, apex, j, prior):
    guard()
    q, upper, lower = job[1:4]
    signal = exp.screen(upper,lower,q,guard)
    assert signal==prior['metrics']['base']['reverse']
    i = 8000+j
    changed = np.eye(4)
    changed[:3,3] = [.13,-.04,.07]
    def predict(ref):
        guard()
        def synthetic_load(k,**kw):
            assert kw==dict(apply_xform=False,return_xform=True)
            return (*((upper,lower)[k]),(ref,np.eye(4))[k])
        with patch.object(pilot,'load_mesh',side_effect=synthetic_load), \
             patch.object(exp,'digest',side_effect=lambda p:str(p)), \
             patch.object(exp,'require_resources',side_effect=guard):
            data = pilot.load((0,1),i)
            m = exp.base.Measure(data,i)
            assert m.up.shape==(8192,3)
            truth = apply(ref,m.up)
            result = exp.base.metrics(m,q,truth,m.evaluate(ref)[1],None,np.eye(4))
            row = synthetic_row()['trials']
            row[2]['info']['action'] = 'keep'
            d = dict(info=dict(action='regions'),result=result)
            out = exp.process(i,(0,1),['0','1'],dict(keep=row),[None,None,d],
                              dict(L6=dict(candidate=signal)))
            assert out['L0']['action']==out['L4']['action']=='unchanged'
            return out['L6']
    a = predict(np.eye(4))
    b = predict(changed)
    same = a['action']==b['action'] and a['after']['pose']==b['after']['pose']
    assert a['before']['rmse']!=b['before']['rmse']
    z = dict(previous=prior['action'],now=a['action'],same=same,deep=signal['deep'],
             before=a['before']['rmse'],after=a['after']['rmse'])
    if a['action'] in ('twist','contact'):
        pose = np.asarray(a['after']['pose'])
        z['dense'] = evaluate(job,dict(selected=pose),apex,[8001,j])['selected']
        assert z['dense']['reverse']==a['reverse']
    else:
        assert a['before']==a['after']
    return z


def run():
    guard()
    assert seal(SOURCE)==read(SOURCE/'done.json')==dict(n=112,sha256='f80a8333fdc37d0d53962627dccd3394b165d15dbd5e8eb5eafed3ea3ef56bca')
    OUT.mkdir(parents=True)
    for j,(k,i,h,job,apex) in enumerate(cases(SHAPES,SITES,HEIGHTS),1):
        guard()
        d = OUT/str(k)
        d.mkdir(exist_ok=True)
        prev = read(SOURCE/'fresh'/f'{k}-{i}-{h}.json')
        write(d/f'{i}-{h}.json',trial(job,apex,j,prev))
        if j%12==0:
            print('saved',j)
    meta = seal(OUT)
    assert meta['n']==48
    write(OUT/'done.json',meta)
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit(77)
    run()
