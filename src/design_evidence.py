"""S195. Audit with optional stopping under a partly specified assignment law.

One-based odds and evens each contain m positions. K is #right on odds,
also #left on evens. Assume uniform paths within K, allowing ANY distribution
of K. Treat a hit H_i as a right at an odd position or a left at an even one.
Let a_i count previous hits among positions of this parity and let r_i be
the number of its remaining positions. For a possible K=k the previsible
assignment probability of H_i=1 is v_i(k)=(k-a_i)/r_i. Exogenous pre-task
context and score D_i (a tilt favoring H_i=1) are allowed. The sharp null
requires this probability still to be v_i(k) after conditioning on past
observations, earlier labels, and the just-recorded current score.

The log product L_t(k) sums H_i*D_i-log(1-v_i(k)+v_i(k)*exp(D_i)).
Given K=k the product has conditional mean one at every step and is a
nonnegative martingale. It does not need score calibration. Scores may reuse
all earlier labels for this audit. A separate deployed classifier never
receives true prior labels. The minimum product over k compatible at t
is at most the product for the true k at all t. Thus its expected value
at every bounded stopping time is at most one under any fixed k and
any mixture of k. The minimum need not itself be a supermartingale.
At the endpoint only the observed count survives. At intermediate times
there is no need to learn K from later labels. Each log term is convex in
k (negative log of a positive affine function). Discrete bisection therefore
finds a minimizer on [max observed hits, m-max observed misses] with O(log m)
product evaluations per prefix. Complete randomization is unnecessary.

Under a particular known law over K, the design probability before the
current observation instead averages v_i(k) using the posterior on k
given earlier assignments alone. Using this averaged probability after
observing scores requires the corresponding previsible null given the past,
which need not follow from the count-conditional null. Report separately.
"""
import numpy as np
from transposition import controls

def local(y,logit,m):
    y=np.asarray(y);s=np.asarray(logit,float)
    if (int(m)!=m or m<1 or y.ndim!=1 or not 0<len(y)<=2*m or s.shape!=y.shape or
        not np.isfinite(s).all() or not np.isin(y,[0,1]).all()):raise ValueError('Invalid cue stream')
    j=np.arange(len(y));h=np.where(j%2==0,y,1-y).astype(int)
    d=s*np.where(j%2==0,1,-1)
    by=(j%2==0).astype(int)
    pairs=np.stack([by,1-by],1)
    hits=(pairs*h[:,None]).cumsum(0)
    misses=pairs.cumsum(0)-hits
    low=hits.max(1);high=m-misses.max(1)
    if np.any(low>high):raise ValueError('Unbalanced stream')
    used=(hits*pairs).sum(1)-h
    return h,d,used,m-j//2,low,high

def increment(h,d,v):
    if np.any((v<0)|(v>1)):raise ValueError('Invalid probability')
    with np.errstate(divide='ignore'):
        return h*d-np.logaddexp(np.log1p(-v),np.log(v)+d)

def lower(y,logit,m):
    h,d,a,r,lo,hi=local(y,logit,m)
    out=np.zeros(len(y));arg=np.zeros(len(y),int)
    for t,(l,u) in enumerate(zip(lo,hi),1):
        def objective(k):return increment(h[:t],d[:t],(k-a[:t])/r[:t]).sum()
        while l<u:
            z=(l+u)//2
            if objective(z+1)<objective(z):l=z+1
            else:u=z
        arg[t-1]=l;out[t-1]=objective(l)
    return out,arg

def sweep(y,logit,m,prior=None):
    """Complete grid as a reference, posterior on K uses past allocations only."""
    h,d,a,r,lo,hi=local(y,logit,m)
    k=np.arange(m+1)
    prob=np.asarray(prior if prior is not None else controls(m)['swap'],float).copy()
    if prob.shape!=(m+1,) or min(prob)<0 or not np.isclose(prob.sum(),1.):raise ValueError('Prior')
    v=(k-a[:,None])/r[:,None]
    support=(k>=lo[:,None])&(k<=hi[:,None])
    # Infeasible k values have zero mixture probability. Mask outside grid support
    # only after recording estimates for the corresponding prefix histories.
    v=np.clip(v,0.,1.)
    w=np.where(h[:,None]==1,v,1-v)
    before=np.vstack([prob,prob*w[:-1].cumprod(0)])
    if (before.sum(1)==0).any() or not np.any(support[-1]&(prob>0)):raise ValueError('Unsupported path')
    design=(v*before).sum(1)/before.sum(1)
    exact=increment(h,d,design).cumsum()
    terms=increment(h[:,None],d[:,None],v)
    grid=np.where(support,terms.cumsum(0),np.inf)
    rho=grid.min(1)
    return dict(robust=rho,nominal=exact,aligned=design,grid=grid,probability=w.prod(0)@prob)

def uniform(y,logit,m):
    y=np.asarray(y)
    v=(m-y.cumsum()+y)/(2*m-np.arange(len(y)))
    return increment(y,logit,v).cumsum()
