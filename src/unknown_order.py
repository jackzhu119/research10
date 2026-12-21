"""S156. Compare the location of disjoint groups using no held labels.

M_q(L) is the mean of product_i L[i,y_i] over the assignments with class
counts q. For 2K observations L, split at K, define

    E(L) = M_1(L[:K]) M_1(L[K:]) / M_2(L).

For every row permutation pi the denominator and all multiplicative
row-specific factors and common column-specific factors cancel from
the comparison. Averaging the numerator over the comb(2K,K) possible
row splits gives the denominator. Indeed, each assignment of two of
each class appears for exactly 2**K ways of choosing the first packet.
This gives a finite-sample expectation of 1 conditional on the unordered
rows when the split is uniform, even for a misspecified likelihood.
Its upper bound is comb(2K,K) / 2**K since all terms are nonnegative
and no assignment can appear more than once for any particular split.

A product of nonoverlapping factors has the same expected value under
independent uniform within-block reordering. This assumption is NOT
guaranteed by EEG. It does not entail optional-stopping validity for
a process observed inside each pair or arbitrary temporal dependence.
Mixture predictions below are a strategy, not a full schedule posterior.
"""
import math
import numpy as np
from scipy.special import logsumexp
from quota import states,collect,normalize,winners
from translation import edges

def log_M(scores,b):
    """Assignments averaged without replacement in a batch, O(states)."""
    s=np.asarray(scores,float)
    if s.ndim!=3 or not np.isfinite(s).all():raise ValueError
    m,n,k=s.shape
    if n!=b*k or not 2<=k<=7 or b not in [1,2]:raise ValueError
    mass=np.zeros((1,m))
    for t,e in enumerate(states((b,)*k)):
        path=mass[e.source]+e.weight[:,None]+s[:,t].T[e.label]
        mass=collect(path,e.target,e.m)
    assert mass.shape==(1,m)
    return mass[0]

def evidence(pairs):
    """Rows of probabilities or scores must be supplied on a log scale."""
    x=np.asarray(pairs,float)
    n,t,k=x.shape
    if t!=2*k:raise ValueError
    a=log_M(x.reshape(2*n,k,k),1).reshape(n,2).sum(1)
    value=a-log_M(x,2)
    naive=a-(logsumexp(x,axis=2)-np.log(k)).sum(1)
    if np.max(value)>np.log(math.comb(2*k,k)/2**k)+1.e-7:raise ArithmeticError('Bound')
    return np.stack([value,naive],axis=1)

def all_starts(s):
    n,k=s.shape
    if n<2*k:return np.empty((0,2))
    i=np.arange(n-2*k+1)
    return evidence(s[i[:,None]+np.arange(2*k)])

def balanced(scores,avg):
    """At every endpoint, subtract the same past mean from all rows so far."""
    n,k=scores.shape
    h=(n+k-1)//k
    x=np.zeros((h*k,k));x[:n]=scores
    mean=np.zeros_like(x);mean[:n]=avg
    mean=mean.reshape(h,k,k);x=x.reshape(h,k,k)
    pred=np.empty_like(x);mass=np.zeros((1,h))
    for j,(e,src,end) in enumerate(edges(k)):
        local=mass[e.source]+e.weight[:,None]+x[:,j].T[e.label]
        adjusted=local-(end@mean[:,j].T)[e.target]
        pred[:,j]=normalize(collect(adjusted,e.label,k).T)
        mass=normalize(collect(local,e.target,e.m).T).T
    return pred.reshape(-1,k)[:n]

def replay(r,g,sliding=None):
    """Input centered dot products and Gram in matched natural units.

    Values for all possible starts can be cached on the *same* stream.
    A value from i:i+2k first enters the choice at i+2k, never earlier.
    No use of stream duration except for storage and end-of-run truncation.
    """
    r=np.asarray(r,float);g=np.asarray(g,float);n,k=r.shape
    if not np.isfinite(r).all() or not np.isfinite(g).all() or n==0 or g.shape!=(k,k):raise ValueError
    s=r-.5*np.diag(g)
    if sliding is None:sliding=all_starts(s)
    if sliding.shape!=(max(n-2*k+1,0),2):raise ValueError
    avg=np.zeros_like(r)
    avg[1:]=r.cumsum(0)[:-1]/np.arange(1,n)[:,None]
    unary=normalize(s-avg)
    experts=np.broadcast_to(unary,(k+1,n,k)).copy()
    updates=np.zeros((2,k+1,n))
    for d in range(k):
        if d<n:experts[d,d:]=balanced(s[d:],avg[d:])
        start=np.arange(d,n-2*k,2*k)
        if len(start):updates[:,d,start+2*k]=sliding[start].T
    cumulative=updates.cumsum(2)
    prior=np.log(np.r_[np.full(k,.5/k),.5])[:,None]
    out=dict(unary=unary)
    for label,w in [('invariant',cumulative[0]),('iid',cumulative[1]),('static',0.)]:
        scale=(w+prior).T
        weight=normalize(scale)
        out[label]=logsumexp(experts+weight.T[:,:,None],axis=0)
    # Fixed-length diagnostics computed separately from the causal decisions.
    equal=max(0,(n-k+1)//(2*k))
    idx=np.arange(k)[:,None]+2*k*np.arange(equal)
    final=sliding[idx].sum(axis=1).T
    return out,experts[:-1],final,cumulative

def fraction(scores,index):
    return float(winners(scores[None])[0,index])
