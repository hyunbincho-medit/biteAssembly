"""KKT and independent SLSQP checks on well conditioned synthetic inputs."""
import numpy as np
from scipy.optimize import minimize
from .test_rank_noise_t017 import guard
from .budget_relief_t017 import constrained


def check():
    rng = np.random.default_rng(8200)
    errors = []
    for _ in range(100):
        guard()
        b,j = rng.normal(size=(2,10,6))
        h = b.T@b+np.eye(6)
        cost = j.T@j+.03*h
        row = rng.normal(size=6)
        v = np.linalg.solve(h,row)
        u = np.linalg.solve(cost,row)
        delta = rng.uniform(.04,.55)
        x = delta*v/(row@v)
        y = delta*u/(row@u)
        cap = np.sqrt(.75*x@h@x+.25*y@h@y)
        assert constrained(cost,h,row,delta,.99*np.sqrt(x@h@x)) is None
        assert np.allclose(constrained(cost,h,row,delta,1.01*np.sqrt(y@h@y))[0],y)
        z,lam = constrained(cost,h,row,delta,cap)
        grad = (cost+lam*h)@z
        assert np.linalg.norm(grad-row*(row@grad)/(row@row))<1e-9 and lam>0
        assert abs(z@h@z-cap**2)<1e-9 and abs(row@z-delta)<1e-10
        ref = minimize(lambda p:p@cost@p,x,jac=lambda p:2*cost@p,method='SLSQP',
            constraints=[dict(type='eq',fun=lambda p:row@p-delta,jac=lambda p:row),
                         dict(type='ineq',fun=lambda p:cap**2-p@h@p,jac=lambda p:-2*h@p)],
            options=dict(ftol=1e-11,maxiter=300))
        assert ref.success
        errors.append(np.linalg.norm(ref.x-z))
    print(len(errors),max(errors))
    assert max(errors)<1e-5


if __name__=='__main__' and __debug__:
    check()
