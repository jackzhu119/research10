"""S186. A finite-transposition law for a public two-class BCI protocol.

The deposited loop prepends L then R, starting an array R L ... R L.
m independent pairs of uniform indices, drawn with replacement from 2m
positions, specify m transpositions. This idealized law assumes no
cross-draw dependence or bias. It does not reconstruct actual random draws.

K = number of right cues on odd (one-based) positions. Equivalently K is
the number of left cues on evens. At K=k, two ordered draws have
2(m-k)^2 ways to increase K and 2k^2 ways to decrease K among (2m)^2.
Symmetry within each parity is preserved at every transition. Thus the
exact law gives each string in cell k probability P(K=k)/C(m,k)^2.
The expectation of K-m/2 contracts by 1-1/m at every swap. This yields
the analytic marginal agreement after m swaps, not an estimated tilt.
The switch probability is E[(K/m)^2+(1-K/m)^2] by conditional symmetry.
"""
from math import comb
import numpy as np
from scipy.special import softmax
from scipy.optimize import brentq

def kernel(m):
    if type(m) is not int or m<1:raise ValueError('Positive integer required')
    x=np.arange(m+1)
    up=2*(m-x)**2;down=2*x**2
    M=np.diag(up[:-1],1)+np.diag(down[1:],-1)+np.diag(4*m*m-up-down)
    assert np.all(M.sum(1)==4*m*m)
    return M

def distribution(m,t=None):
    M=kernel(m)/(4*m*m)
    if t is None:t=m
    if type(t) is not int or t<0:raise ValueError
    p=np.linalg.matrix_power(M,t)[-1]
    np.testing.assert_allclose(p.sum(),1.)
    np.testing.assert_allclose(p@np.arange(m+1)/m,.5+.5*(1-1/m)**t)
    return p

def controls(m):
    k=np.arange(m+1)
    p=distribution(m)
    null=np.array([comb(m,int(j))**2/comb(2*m,m) for j in k])
    weight=brentq(lambda w:(softmax(np.log(null)+w*k)-p)@k,-32,32)
    return dict(swap=p,uniform=null,tilt=softmax(np.log(null)+weight*k))

def diagnostics(y):
    if y.ndim!=2 or y.shape[1]%2 or not (np.abs(y)==1).all() or not (y.sum(1)==0).all():
        raise ValueError('Balanced signed runs only')
    n,m=len(y),y.shape[1]//2
    a=np.stack([y[:,::2],-y[:,1::2]],1)>0
    k=a[:,0].sum(1)
    np.testing.assert_array_equal(k,a[:,1].sum(1))
    col=a.mean(0)
    deviations=np.sum((col-col.mean())**2)
    expectation=2*m*np.sum(k/m*(1-k/m))/n**2
    stat=dict(runs=n,accuracy=k.mean()/m,switch=(y[:,1:]!=y[:,:-1]).mean(),
         count_var=k.var(ddof=1),deviation=deviations,reference=expectation)
    return k,stat
