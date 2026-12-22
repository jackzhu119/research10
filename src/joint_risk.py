"""S180. A single log forecast under hidden, partially spent quotas.

A positive quota n has pi=n/N. Conditional on remaining counts c with sum r,
the next label law before current evidence is v=c/r. Write a=v/pi, and
d^a_i = d_i a_i / <d,a>. Under independent emissions with the same class
conditionals, the conditional posterior is p^a for unary p. Let W be the
posterior over remaining states INCLUDING the current observation, but
BEFORE consuming its unknown label. Then q=sum_a W_a p^a.

Expected ordinary gain and conditional regret of d relative to p are
 G(d)=sum_i q_i log(d_i/p_i),  R(d)=sum_a W_a KL(p^a || d^a).
R(d)=0 iff d_i/p_i is constant on the support of each positive-mass row,
equivalently constant on each connected component of the co-availability
graph. At r>=2 with all histories possible every pair of distinct classes
can remain jointly, and equality forces d=p. At r=1 there is no constraint.

Writing z=log unnormalized d, half of G-R is, up to a constant,
 q.z - (1/2)log sum exp z - (1/2)sum_a W_a log <exp z,a>.
The first log-normalizer is strictly convex modulo translations. The
stationary solution is unique and obeys 2q=d+sum_a W_a d^a. It exists:
take a free all-ones row of mass 1/2 and rows a of masses W_a/2. A strictly
supported feasible table has rows q/2 and W_a*p^a/2. Matrix scaling
to row masses and column sums q supplies a unique column factor modulo
scale; normalize it to d. This is iterative proportional fitting. Comparing
the optimum to p and q and using G(d)<=G(q) implies all frontier inequalities.

At zero evidence p=q=pi and W is hypergeometric over r remaining items.
C(x)=diag(x)-xx'. Then E C(v)=C(pi)-Cov(v). Sampling without replacement,
Cov(v)=(N-r)/(r*(N-1)) C(pi). Thus E C(v)=kappa C(pi), where
kappa=N(r-1)/(r*(N-1)). The gradient of G-R at log p is q-p; its negative
Hessian at zero signal is (1+kappa) C(pi). To first order, up to a common
constant, log d=log p+(log q-log p)/(1+kappa). This local formula has no
claim of exact optimality at finite signal strength.
"""
from functools import lru_cache
from itertools import product
import numpy as np
from scipy.special import logsumexp
from quota import states,collect,normalize

def curvature(N,r):
    if not 1<=r<=N or N<2:raise ValueError('Invalid number remaining')
    return N*(r-1)/(r*(N-1))

@lru_cache(maxsize=8)
def rows(quota):
    n=np.array(quota,int);N=n.sum()
    if N<2 or min(n)<1 or not np.array_equal(n,quota):raise ValueError('Invalid quota')
    groups=[[] for _ in range(N)]
    for t in product(*(range(v+1) for v in n)):
        if sum(t)<N:groups[sum(t)].append(t)
    return [(np.array(u),(n-np.array(u))/(N-i)/(n/N)) for i,u in enumerate(groups)]

def current(p,w,a):
    """E over the hidden remaining states of a reweighted distribution."""
    return p*((w/(p@a.T))@a)

def scale_table(q,w,a):
    if (q.ndim!=2 or w.shape!=(len(q),len(a)) or a.ndim!=2 or q.shape[1]!=a.shape[1] or
        min(q.min(),w.min(),a.min())<0 or np.any(q==0) or np.any(a.sum(1)<=0)):
        raise ValueError('Invalid table')
    d=q.copy()
    for step in range(1,10001):
        column=.5*(d+current(d,w,a))
        diff=q/column
        if np.max(abs(diff-1))<=1.e-12:break
        d*=diff
        d/=d.sum(1,keepdims=True)
    else:raise ArithmeticError('Column scaling has not converged')
    if not np.isfinite(d).all():raise ArithmeticError('Non-finite fit')
    return d,step

def utility(p,q,d,w,a):
    """Conditional expectations given the modeled observed prefix, including current score."""
    gain=(q*np.log(d/p)).sum(1)
    regret=-gain+(w*np.log((d@a.T)/(p@a.T))).sum(1)
    return np.stack([gain,regret,gain-regret],axis=1)

def solve(p,w,a,N,r):
    q=current(p,w,a)
    d,steps=scale_table(q,w,a)
    approx=np.exp(normalize(np.log(p)+np.log(q/p)/(1+curvature(N,r))))
    u=utility(p,q,q,w,a);v=utility(p,q,d,w,a);z=utility(p,q,approx,w,a)
    if min(u.min(axis=0)[:2].min(),v.min(),(u[:,:2]-v[:,:2]).min(),(v[:,2]-u[:,2]).min(),
           (v[:,2]-z[:,2]).min()) < -1.e-9:raise ArithmeticError('Joint objective bound failed')
    return dict(unary=p,quota=q,joint=d,curvature=approx),dict(quota=u,joint=v,curvature=z),steps

def filtration(scores,quota,offset=None):
    """Scores are [streams, positions, class] log likelihoods before adding log pi.
    Row shifts are allowed. A common shift for older likelihoods, recomputed
    from strictly earlier packets by the caller, is optional. The dynamic
    program uses only current/past slices, never true test counts.
    """
    n=np.array(quota,int);N=int(n.sum());pi=n/N
    s=np.asarray(scores,float);offset=np.zeros_like(s) if offset is None else np.asarray(offset,float)
    if (s.ndim!=3 or offset.shape!=s.shape or s.shape[2]!=len(n) or not 1<=s.shape[1]<=N or
        not np.isfinite(s).all() or not np.isfinite(offset).all()):raise ValueError('Invalid score stream')
    v=np.zeros((1,len(s)))
    for j,(edge,(used,a)) in enumerate(zip(states(tuple(quota)),rows(tuple(quota)),strict=True)):
        if j==s.shape[1]:break
        assert len(a)==edge.n
        corr=offset[:,j]
        p=np.exp(normalize(s[:,j]-corr+np.log(pi)))
        # Past mass on count states, corrected using only their counts.
        before=normalize(v.T-corr@used.T)
        w=np.exp(normalize(before+np.log(p@a.T)))
        yield p,w,a
        next_score=v[edge.source]+edge.weight[:,None]+s[:,j].T[edge.label]
        v=normalize(collect(next_score,edge.target,edge.m).T).T

def predict(scores,quota,offset=None,detail=False):
    out=[];risk=[];steps=[];N=sum(quota)
    for j,(p,w,a) in enumerate(filtration(scores,quota,offset)):
        a1,u,l=solve(p,w,a,N,N-j)
        out.append(a1);risk.append(u);steps.append(l)
    ans={k:np.log(np.stack([v[k] for v in out],1)) for k in out[0]}
    if not detail:return ans
    return ans,{k:np.stack([v[k] for v in risk],1) for k in risk[0]},steps

def audit_counts(y,quota):
    """Used only for evaluation. Quotas reset at each complete block."""
    n=np.array(quota,int);N=n.sum();K=len(n);y=np.asarray(y)
    if not len(y) or len(y)%N or min(y)<0 or max(y)>=K or not np.issubdtype(y.dtype,np.integer):
        raise ValueError('Need complete legal labels')
    indicator=np.eye(K,dtype=int)[y.reshape(-1,N)]
    if not np.all(indicator.sum(1)==n):raise ValueError('Quota mismatch')
    unused=n+indicator-indicator.cumsum(1)
    return (unused/unused.sum(2,keepdims=True)).reshape(-1,K)

def measure(y,logp,quota):
    pi=np.array(quota)/sum(quota);r=audit_counts(y,quota);idx=np.arange(len(y))
    if logp.shape!=r.shape or not np.isfinite(logp).all():raise ValueError('Bad probabilities')
    np.testing.assert_allclose(logsumexp(logp,axis=1),0,atol=1.e-9)
    u=logp-np.log(pi)
    gain=u[idx,y]
    # Evaluate log(d^a_y/v_y), with convention zero contribution for absent actions.
    normalizer=logsumexp(u,b=r,axis=1)
    conditional=gain-normalizer
    best=logp==logp.max(1,keepdims=True)
    return dict(total=gain,choice=conditional,exposure=normalizer,joint=.5*(gain+conditional),
        accuracy=best[idx,y]/best.sum(1))
