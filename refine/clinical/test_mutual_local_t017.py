"""Test whether local stability replaces independent full search on resampling."""
from unittest.mock import patch
from . import test_mutual_resample_t017 as sample
from . import mutual_t017 as model


def run(period,flip):
    original = model.propose
    candidate = None
    def local(mesh,v,n,start,prior,guard):
        nonlocal candidate
        guard()
        if candidate is None:
            p,info = original(mesh,v,n,start,prior,guard)
            if info['action']=='ranked':
                candidate = p.copy()
            return p,info
        p,info = model.predict(mesh.up,v,n,candidate)
        candidate = None
        if 'reason' not in info and model.rigid(p):
            stats,mask,_ = mesh.evaluate(p)
            if stats['suspected_mm2']==0 and stats['contact_mm2']>=100 and mask.sum()>=18:
                return p,dict(action='ranked')
        return prior,dict(action='rejected')
    with patch.object(model,'propose',side_effect=local):
        sample.run(period,flip)
    assert candidate is None


if __name__=='__main__':
    for flip in (False,True):
        for p in (3.5,4.5,5.5):
            run(p,flip)
