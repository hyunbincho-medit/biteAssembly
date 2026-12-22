"""E033. Retry a residual collision outside the weak-contact branch."""
from math import isfinite
from .motion_guard import rigid


def eligible(first, last):
    for x in (first,last):
        if not all(isfinite(x[k]) and x[k]>=0 for k in
                   ('valid','contact_mm2','depth_mm','suspected_mm2')):
            return False
    return (first['depth_mm']>=1.5 and first['suspected_mm2']>=10
            and last['valid']>=100 and 50<=last['contact_mm2']<75
            and last['suspected_mm2']>0 and last['depth_mm']>0)


def accept(old, new, count):
    return (count>=18 and new['valid']>=old['valid']
            and new['contact_mm2']>=max(100.,1.5*old['contact_mm2'])
            and new['suspected_mm2']==new['depth_mm']==0)


def propose(mesh, low, ln, start, prior, guard):
    from .fast_live_t017 import search
    if not (rigid(start) and rigid(prior)):
        raise ValueError('invalid geometry')
    guard()
    old = mesh.evaluate(prior)[0]
    if not eligible(mesh.evaluate(start)[0],old):
        return prior,dict(action='unchanged')
    pose,action = search(mesh,low,ln,start,prior,old,'strong',guard)
    if action!='tangent':
        return prior,dict(action=action)
    new,mask,_ = mesh.evaluate(pose)
    if not accept(old,new,int(mask.sum())):
        return prior,dict(action='residual')
    return pose,dict(action='clear')


def test_bounds():
    x = dict(valid=100,contact_mm2=50,depth_mm=1.5,suspected_mm2=10)
    y = dict(valid=100,contact_mm2=100,depth_mm=0,suspected_mm2=0)
    assert eligible(x,x) and accept(x,y,18)
    assert not eligible(dict(x,depth_mm=1.4999),x)
    assert not eligible(dict(x,suspected_mm2=9.99),x)
    for a in (49.99,75,float('nan')):
        assert not eligible(x,dict(x,contact_mm2=a))
    assert not eligible(x,dict(x,suspected_mm2=0))
    assert not accept(x,y,17) and not accept(x,dict(y,depth_mm=.501),18)
    assert not accept(dict(x,contact_mm2=70),y,18)
    assert not accept(x,dict(y,valid=99),18)
