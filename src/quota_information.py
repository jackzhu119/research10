"""S360. Exact design recursion for conditional one-step information.

History h permits a subset of actions leading to viable states h_i.
The action probabilities p can be chosen freely there. An i response
has mean theta*a_i + d_i' beta_h with arbitrary history-specific
nuisance and a common slope theta. Equal-variance martingale errors,
known assignments and exogenous hard constraints give local residual
information (suppressing inverse variance)
   I(p) = min_b sum p_i (a_i - d_i'b)^2.
Indeed the residual r_i=a_i-d_i'b at a minimizer satisfies D' diag(p) r=0,
sum p_i r_i a_i=I and sum p_i r_i^2=I. Thus the residual score after
subtracting the true conditional mean is a martingale with variance
equal to information (unit errors); scores add over time. At a conditional
Gaussian null, residualization is also the nuisance score projection.
This is a design information criterion. With arbitrary changing effects
it can define a changing overlap target. It is not a promised gain in
finite-sample mean squared error. Action-dependent future assignment
sets, temporal noise correlations and multistep exposures need new models.

For daughter values v_i (already optimized from that state), the value is
  max_p { I(p)+p'v } = min_b max_i { v_i + (a_i-d_i'b)^2 }.
One inequality is immediate. A minimizer on the right exists by
restricting to the closed column space of D and using coercivity there.
Zero is in the convex hull of gradients of the active quadratics, so
their convex combination gives p supported on tight indices satisfying
the normal equations. This proves equality and recovers a policy. The
value is the smallest lambda >= max v with the intervals
  |a_i - d_i'b| <= sqrt(lambda-v_i)
simultaneously feasible. A nuisance constant alone therefore reduces to
intersecting scalar intervals. Full observed histories can be merged when
future values, viability and this one-step objective depend only on the
state. Conditioning on a richer history cannot then improve the optimum.

If D spans the kernel of a contrast c and a=sign(c), normalize
w=abs(c)/sum abs(c). Then I=1/sum(w_i^2/p_i), with zero if a necessary
alternative is impossible. This follows by weighted Cauchy-Schwarz or
from the residual with c'r=sum abs(c). At the minimax bound the residual
can take any values with that single constraint. Hence
    sum w_i sqrt(lambda-v_i) >= 1
is necessary and sufficient. If strict at max v, put all mass on
maximizers and forgo the current contrast. Otherwise in the interior
the optimal law is proportional to w_i/sqrt(lambda-v_i). If equality
holds exactly at max v, a deterministic maximizing action is optimal,
and any other optimizers must satisfy the active normal equations.
Actions of zero contrast coefficient are included in max v but omitted
from the root equation. Missing required actions force immediate
information zero. A binary equal-weight contrast gives 4p(1-p),
p=clip(1/2+(v0-v1)/8) with the clipping determined analytically.
A fixed inventory state with any required category exhausted has zero
future value. These terminal zeros are not dropped or normalized away.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import sqrt
import numpy as np
from scipy.optimize import brentq

@dataclass(frozen=True)
class Decision:
    value:float
    probability:np.ndarray
    current:float

def info(p,weight=None):
    p=np.asarray(p,float)
    if p.ndim!=1 or not len(p) or np.any(p<0)or abs(p.sum()-1)>1.e-8:raise ValueError('probabilities')
    w=np.ones_like(p) if weight is None else abs(np.asarray(weight,float))
    if w.shape!=p.shape or not (w.sum()>0 and np.isfinite(w).all()):raise ValueError('weights')
    w=w/w.sum();k=w>0
    return 0. if np.any(p[k]<=0) else 1./np.sum(w[k]**2/p[k])
def binary(a,b):
    p=min(1.,max(0.,.5+(a-b)/8.))
    r=4*p*(1-p)
    return (p*a+(1-p)*b+r,p,r)
def choose(v,contrast=None,allowed=None):
    v=np.asarray(v,float)
    w=np.ones_like(v)if contrast is None else abs(np.asarray(contrast,float))
    ok=np.ones_like(v,dtype=bool)if allowed is None else np.asarray(allowed,bool)
    if v.ndim!=1 or not ok.any()or v.shape!=ok.shape or w.shape!=v.shape or not w.sum()>0:
        raise ValueError('decision')
    if not np.isfinite(v[ok]).all()or not np.isfinite(w).all():raise ValueError('finite entries')
    w=w/w.sum()
    high=v[ok].max();diff=np.where(ok,high-v,0.)
    f=lambda a:float(w@np.sqrt(diff+a)-1)
    if np.any(~ok&(w>0))or f(0)>=0:
        p=((v==high)&ok).astype(float);p/=p.sum()
        return Decision(high,p,0.)
    if len(v)==2 and w[0]==w[1]:
        t,x,g=binary(*v);return Decision(t,np.array([x,1-x]),g)
    extra=brentq(f,0,1.01,xtol=5.e-324,rtol=2.e-15,maxiter=250)
    p=w/np.sqrt(diff+extra);p/=p.sum()
    return Decision(float(high+extra),p,info(p,w))
def binary_inventory(n):
    if n<0:raise ValueError('length')
    opt=np.zeros(1);plain=np.zeros(1)
    for size in range(1,n+1):
        a=opt[:-1];b=opt[1:];p=np.clip(.5+(a-b)/8.,0.,1.)
        opt=np.r_[0.,a*p+b*(1-p)+4*p*(1-p),0.]
        q=np.arange(1,size)/size
        plain=np.r_[0.,q*plain[:-1]+(1.-q)*plain[1:]+4*q*(1-q),0.]
        yield size,opt,plain,p
def inventory_solver():
    """Equal-weight labels, values symmetric in permutations of inventory."""
    @lru_cache(None)
    def V(x):
        if x[0]==0:return 0.,0.
        a,b=zip(*(V(successor(x,i))for i in range(len(x))))
        m=sum(x);q=np.array(x)/m
        return choose(a).value,info(q)+q@b
    def successor(x,i):
        return tuple(sorted(x[:i]+(x[i]-1,)+x[i+1:]))
    def solve(x):
        x=tuple(map(int,x))
        if len(x)<2 or min(x)<1:raise ValueError('positive initial counts')
        a,b=zip(*(V(successor(x,i))for i in range(len(x))))
        u=choose(a)
        v,r=V(tuple(sorted(x)))
        return dict(optimum=v,uniform=r,probability=u.probability,
                 immediate=u.current,states=V.cache_info().currsize)
    return solve
