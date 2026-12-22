from .moderate_t017 import eligible,choose
from .route_t017 import branch


def test_moderate():
    a = dict(depth_mm=.5,valid=150,suspected_mm2=1,contact_mm2=20)
    b = dict(a,valid=100,contact_mm2=49)
    assert eligible(a,b) and branch(a,b)=='keep'
    for k,x in [('depth_mm',1.5),('depth_mm',.49),('contact_mm2',20.01),('suspected_mm2',0)]:
        assert not eligible(dict(a,**{k:x}),b)
    for k,x in [('valid',99),('contact_mm2',50)]:
        assert not eligible(a,dict(b,**{k:x}))
    c = dict(b,contact_mm2=100)
    assert choose(b,c,18,6)
    for k,x in [('contact_mm2',99.99),('valid',99),('depth_mm',.51),('suspected_mm2',1.01)]:
        assert not choose(b,dict(c,**{k:x}),18,6)
    for x in (6.01,float('nan'),-1):
        assert not choose(b,c,18,x)
    assert not choose(b,c,17,5)


if __name__=='__main__':
    test_moderate()
