"""S206. Conditional evidence with selective, target-dependent recording.

At step i let U include all underlying measurements that could be queried
by the recording rule, X=X(U) if Y=1, Z=Z(U) if Y=0. Given the history and U
the assignment chance under the null is still p. The choice of the readout
itself may depend arbitrarily on Y. Require f(X)<=g(Z) for every compatible
pair with 0<f,g<1. Functions may be trained on earlier data. Any violation
of the observation relation or of the assignment law can invalidate this.

For h(v)=p*v/(p*v+(1-p)*(1-v)), h is increasing. The expected multiplier
given history and U is h(f)+1-h(g)<=1. Evaluate only the observed term,
divided by its assignment probability. For deterministic assignments use 1.
This supplies a nonnegative test supermartingale and hence Ville's bound
at any stopping time. No input of the unobserved reading is required.
The proof also works for complete scored data with f=g. Seeing a request
that controls which path is generated (as opposed to which reading is
logged) can invalidate the null. A rejection could be driven by software,
task-specific movement, evoked or feedback activity.

Unknown affine count law. With r=f(X) when Y=1, r=g(Z) otherwise, the
alternative multiplier 1+theta*(Y-p)*(2*r-1) has conditional expectation
1+2*theta*p*(1-p)*(f-g)<=1 for 0<=theta<=1. Thus S197's integrated
product and feasible vertex minimum still apply. Given a fixed prefix
and f,g that do not change with candidate counts, the new gains are
affine. Taking endpoints requires S197's continuous mixture. The odds
version has convex negative log denominator in counts, so it need not
have a vertex minimum. When the profile below is conditioned on, it is
used only as an assignment audit, not for generating model forecasts.
"""
from itertools import groupby
from math import factorial,prod
from fractions import Fraction
from collections import Counter
import numpy as np

def bits(y):
    y=np.asarray(y)
    if y.ndim!=1 or not len(y) or not np.isin(y,[0,1]).all():raise ValueError('Invalid labels')
    return y.astype(int)

def profile(y):
    y=bits(y)
    a=[[],[]]
    for k,g in groupby(y):a[k].append(sum(1 for _ in g))
    return int(y[0]),tuple(sorted(a[0])),tuple(sorted(a[1]))

def profile_size(w):
    return prod(factorial(len(a))//prod(factorial(z) for z in Counter(a).values()) for a in w[1:])

def profile_law(y,w=None,exact=False):
    """Uniform conditional order of same-class runs for a given multiset.

    At the current length h the possible lengths of the open run are
    remaining entries >=h, in proportion to their multiplicities. It ends
    here if and only if its length is h. When a switch is revealed, remove
    exactly that length from its pool. A known profile can be used with a
    prefix. Without one, use the full realized profile retrospectively.
    """
    y=bits(y)
    if w is None:w=profile(y)
    first,l0,l1=w
    counts=[Counter(l0),Counter(l1)]
    if first!=y[0] or len(y)>sum(l0)+sum(l1) or not (len(w[first+1])-len(w[2-first]) in (0,1)):
        raise ValueError('Unsupported starting profile')
    if any(j<=0 for a in counts for j in a):raise ValueError
    k=first;h=1
    ps=[Fraction(k)]
    for z in y[1:]:
        c=counts[k];possible=sum(v for j,v in c.items() if j>=h)
        if possible==0:raise ValueError('Incorrect run length')
        switch=Fraction(c[h],possible)
        ps.append(switch if k==0 else 1-switch)
        if z==k:
            if switch==1:raise ValueError('Unsupported continuation')
            h+=1
        else:
            if switch==0:raise ValueError('Unsupported switch')
            c[h]-=1;h=1;k=int(z)
            if sum(counts[k].values())<1:raise ValueError
    if not any(v>0 and j>=h for j,v in counts[k].items()):raise ValueError
    return ps if exact else np.asarray(ps,float)

def laws(y):
    y=bits(y)
    return dict(fair=np.full(len(y),.5),
        quota=(y.sum()-y.cumsum()+y)/(len(y)-np.arange(len(y))),
        runs=profile_law(y))

def paired_law(y):
    y=bits(y);p=np.full(len(y),.5)
    p[1::2]=1-y[:len(y)//2*2:2]
    if not np.array_equal(p[1::2],y[1::2]):raise ValueError('Non-paired cue')
    return p

def evidence(y,p,r):
    """Natural-log increments. r is the appropriate floor OR ceiling."""
    y=bits(y);p=np.asarray(p,float);r=np.asarray(r,float)
    if (p.shape!=y.shape or r.shape!=y.shape or not np.isfinite([p,r]).all() or
        np.any((p<0)|(p>1)|(r<=0)|(r>=1)) or np.any(np.where(y,p,1-p)==0)):
        raise ValueError('Undefined probability or certificate')
    return np.log(np.where(y,r,1-r))-np.log(p*r+(1-p)*(1-r))

def affine(y,r,m):
    """Return S197's robust prefix log evidence in the two-cell design."""
    from rank_evidence import log_average
    from design_evidence import local
    if np.any((np.asarray(r)<0)|(np.asarray(r)>1)):raise ValueError
    h,s,a,n,l,u=local(y,2*np.asarray(r)-1,m)
    prefix=np.tri(len(y),dtype=bool)
    def at(k):return log_average(np.where(prefix,(h-(k[:,None]-a)/n)*s,0))
    return np.minimum(at(l),at(u))
