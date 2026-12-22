import numpy as np
from .test_penetration_guard_t017 import ReliefTest
from .penetration_preserve_t017 import propose

def run():
    initial=np.eye(4)
    initial[0,3]=1
    for margin,expected in [(.12,.09),(.24,.045),(.27,.0225),(.28,.01125),(.299,0.)]:
        m=ReliefTest().plane(shallow=margin)
        pose,b,a,why=propose(m,initial,np.eye(4),lambda x:0.,lambda:None)
        assert abs(pose[2,3]-expected)<1e-8
        assert not (b['contact']&~a['contact']).any()
    print('5 contact-preserving trials verified')

if __name__=='__main__':
    run()
