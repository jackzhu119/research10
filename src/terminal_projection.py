"""S209. Exact information projection for correctness plus device status.

One absorbing observed result Z in {0,...,K}, with 0 denoting no observed
command. Request i is in {1,...,K}. The log contains g(Z) and S=1{Z=i}.
The terminal state is exclusive. Stopping at a requested hit on an ongoing
multi-hit path need not satisfy this observation model; see S200 instead.
Let pi_i be a positive mass function, let u_i be the row distribution of
the logged pair conditional on request i, and let A_i map Z to the pair.
The mask g is common. No task inference from the target-indexed pair is
intended. We quantify what it forces about the underlying terminal channel.

For any candidate terminal distribution q, the smallest possible average
KL divergence of the request-specific channels W_i from q is
    sum_i pi_i KL(u_i || A_i q).
This is a chain rule: split q proportionally inside each observed cell,
then multiply by the observed cell probability. A zero-mass cell with
positive observation has infinite divergence. Minimization over q gives
the minimum possible I(request;Z), since for fixed W the minimizing q is
its mixture. This is a standard variational identity. The construction
also gives a feasible least-informative channel and a pointwise witness.

For a group b let a_ib be its observed probability under i. The optimal
mass of b is m_b=sum pi_i a_ib. Condition inside b. If command i belongs
to b, hit h_i among b has reference probability r_i=q_i/m_b. Otherwise
there is no hit constraint there. Thus minimize the weighted sum of binary
KLs with weights w_i=pi_i a_ib, over a simplex of group members. A member
with no hit constraint (including silence) or w_i=0 can absorb slack.
If sum h_i<=1 on weighted members and there is slack, set r_i=h_i.
Otherwise the multiplier solves
   w_i (h_i-r_i)/(r_i*(1-r_i)) = lambda,    sum r_i=1.
For lambda>=0 use the smaller quadratic root, evaluated without cancellation;
for a negative multiplier use complement symmetry. The root formulas include
h_i=0,1 by continuity, projecting onto the appropriate simplex boundary.
All active coordinates are nonincreasing in lambda. This is scalar equation
solving for an identity, not tuning a detector. Each projection sees group
totals and hits alone. All bit units below use a base-2 logarithm.

At an optimum q*, e_i(l)=u_i(l)/(A_i q*)(l) satisfies
  sum_i pi_i e_i(A_i z) <= 1  for every possible z.
Indeed the one-sided derivative of the negative log objective along
pointmass_z - q* is 1 minus this sum. Set unseen 0/0 terms to zero.
Equality holds on the support of q*. This is a certificate of optimality.
If a model was fit using earlier observations, a new latent outcome
independent of the current request under the stipulated assignment law
gives conditional expected factor <=1. No imputation of the hidden result
is used. Predetermined requests supply no evidence. For changing or fixed
quotas the assignment law used here must be updated or conditioned upon.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import rel_entr
from scipy.optimize import brentq

def channels(k):
    if k<2:raise ValueError
    return dict(target=np.zeros(k+1,int),flag=np.r_[0,np.ones(k,int)],full=np.arange(k+1))

def check(mask,k):
    a=np.asarray(mask)
    if (a.shape!=(k+1,) or a.dtype.kind not in 'iu' or a.min()!=0 or a.max()>k or
        not np.array_equal(np.unique(a),np.arange(a.max()+1))):raise ValueError('Use contiguous zero-based group ids')
    return a.astype(int)

def sketch(W,mask):
    """The only step that needs original outcome codes."""
    W=np.asarray(W,float);k=len(W);a=check(mask,k)
    if k<2 or W.shape!=(k,k+1) or not np.isfinite(W).all() or (W<0).any():raise ValueError
    G=W@np.eye(a.max()+1)[a]
    return G,W[np.arange(k),np.arange(1,k+1)]

def conditional(h,w):
    h=np.asarray(h,float);w=np.asarray(w,float)
    if (not len(h) or w.shape!=h.shape or not np.isfinite([h,w]).all() or
        (h<0).any() or (h>1).any() or (w<0).any()):raise ValueError
    active=w>0;v=h[active];u=w[active]
    if len(h)==1:return np.ones(1)
    if not active.all() and v.sum()<=1:
        z=np.zeros(len(h));z[active]=v;z[~active]=(1-v.sum())/(~active).sum()
        return z
    u=u/u.max()
    def positive(b,x):
        z=(2*u*b)/(u+x+np.sqrt((u-x)**2+4*u*x*(1-b)))
        return np.where((b==1)&(x<=u),1.,np.minimum(1.,z))
    def sol(x):return positive(v,x) if x>=0 else 1-positive(1-v,-x)
    def residual(x):return sol(x).sum()-1
    radius=1.
    while residual(radius)>0 or residual(-radius)<0:radius*=2
    lam=brentq(residual,-radius,radius,xtol=1.e-25,rtol=1.e-15,maxiter=250)
    z=np.zeros(len(h));z[active]=sol(lam)
    if abs(z.sum()-1)>1.e-10:raise ArithmeticError('Simplex')
    return z/z.sum()

def information(channel,prior):
    v=np.asarray(channel,float);p=np.asarray(prior,float)
    return p@np.sum(rel_entr(v,p@v),axis=1)/np.log(2)

@dataclass
class Certificate:
    prior:np.ndarray
    mask:np.ndarray
    observed:np.ndarray
    marginal:np.ndarray
    channel:np.ndarray
    e:np.ndarray
    bits:float
    def values(self,y,group,hit):
        y=np.asarray(y);group=np.asarray(group);hit=np.asarray(hit)
        if (y.dtype.kind not in 'iu' or group.dtype.kind not in 'iu' or (y<1).any() or (y>len(self.prior)).any() or
            (group<0).any() or (group>self.mask.max()).any() or not np.isin(hit,[0,1]).all()):raise ValueError
        return self.e[y-1,group,hit.astype(int)]

def project(total,hits,mask,prior=None):
    a=np.asarray(total,float);t=np.asarray(hits,float)
    k=len(a);g=check(mask,k);n=g.max()+1
    pi=np.full(k,1/k) if prior is None else np.asarray(prior,float)
    if (k<2 or a.shape!=(k,n) or t.shape!=(k,) or pi.shape!=(k,) or
       not all(np.isfinite(v).all() for v in [a,t,pi]) or np.any(pi<=0) or not np.isclose(pi.sum(),1,atol=1.e-12,rtol=0) or
       np.any(a<0) or np.any(t<0) or np.any(a.sum(1)<=0)):raise ValueError('Invalid masses')
    own=g[1:];idx=np.arange(k)
    if np.any(t>a[idx,own]):raise ValueError('Negative errors')
    mass=a.sum(1)
    u=np.zeros((k,n,2))
    u[:,:,0]=a;u[idx,own,1]=t;u[idx,own,0]-=t
    u/=mass[:,None,None]
    group=a/mass[:,None]
    m=pi@group
    ratios=np.divide(t,a[idx,own],out=np.zeros(k),where=a[idx,own]>0)
    weights=pi*group[idx,own]
    q=np.zeros(k+1)
    for b in range(n):
        j=g==b
        q[j]=m[b]*conditional(np.r_[0.,ratios][j],np.r_[0.,weights][j])
    if abs(q.sum()-1)>1.e-10:raise ArithmeticError('Marginal')
    # Compute cells directly, without subtracting almost equal numbers.
    state=np.arange(k+1)
    hit=state[None,:]==np.arange(1,k+1)[:,None]
    model=np.zeros_like(u)
    for j in state:model[idx,g[j],hit[:,j].astype(int)]+=q[j]
    if np.any((u>0)&(model==0)):raise ValueError('Unsupported cell')
    e=np.divide(u,model,out=np.zeros_like(u),where=model>0)
    rows=e[idx[:,None],g[None,:],hit.astype(int)]
    v=pi@rows
    if v.max()>1+1.e-9:raise ArithmeticError('Invalid dual witness')
    W=rows*q
    np.testing.assert_allclose(W.sum(1),1,atol=1.e-10)
    r,s=sketch(W,g)
    np.testing.assert_allclose(r,group,atol=1.e-10)
    np.testing.assert_allclose(s,t/mass,atol=1.e-10)
    np.testing.assert_allclose(pi@W,q,atol=1.e-10)
    bits=information(W,pi)
    np.testing.assert_allclose(bits,pi@rel_entr(u,model).sum((1,2))/np.log(2),atol=1.e-10)
    return Certificate(pi,g,u,q,W,e,float(bits))
