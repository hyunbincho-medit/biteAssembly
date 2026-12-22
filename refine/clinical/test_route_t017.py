"""Check disjoint routing, non-finite values and strict boundaries."""
from itertools import product
from .route_t017 import branch


def test_route():
    for a,b,c,d,e,f in product((99,100),(99,100),(5,5.01),(5,5.01,49.9,50),(1.49,1.5),(9.9,10)):
        first = dict(valid=a,contact_mm2=c,depth_mm=e,suspected_mm2=f)
        old = dict(valid=b,contact_mm2=d,depth_mm=0,suspected_mm2=0)
        s = b>=100 and d<50 and e>=1.5 and f>=10
        w = a<100 and b<100 and c<=5 and d<=5
        assert not (s and w)
        assert branch(first,old)==('strong' if s else 'bounded' if w else 'keep')
        for key in old:
            assert branch(first,dict(old,**{key:float('nan')}))=='keep'
            assert branch(dict(first,**{key:-1}),old)=='keep'


if __name__=='__main__':
    test_route()
