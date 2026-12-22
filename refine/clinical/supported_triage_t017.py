"""E032. Suppress weak-contact warnings only on unchanged, supported geometry."""
from math import isfinite
import numpy as np
from .motion_guard import rigid


def warning(start, end, stats):
    if not rigid(start) or not rigid(end):
        return 'invalid'
    area = stats['contact_mm2']
    if any(not isfinite(x) or x<0 for x in (area,stats['valid'],stats['suspected_mm2'])):
        return 'invalid'
    if area>=50:
        return 'clear'
    if (area>0 and stats['valid']>=100 and stats['suspected_mm2']==0
            and np.array_equal(start,end)):
        return 'supported'
    return 'weak'


def test_bounds():
    a,b = np.eye(4),np.eye(4)
    b[0,3] = 1e-12
    s = dict(contact_mm2=1.,valid=100,suspected_mm2=0)
    assert warning(a,a,s)=='supported' and warning(a,b,s)=='weak'
    for change in (dict(valid=99),dict(contact_mm2=0),dict(suspected_mm2=.01)):
        assert warning(a,a,dict(s,**change))=='weak'
    assert warning(a,b,dict(s,contact_mm2=50))=='clear'
    assert warning(a,b,dict(s,valid=float('nan')))=='invalid'
    assert warning(a,a*2,s)=='invalid'
