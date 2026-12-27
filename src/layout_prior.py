"""Finite-set ranking under a published target count, margins and separation.

Indices are zero-based. Spacing 5 permits positions i and i+5.
For uniformly weighted admissible sets, a top-m list maximizing expected
target count takes the m largest inclusion probabilities. The same
statement holds for arbitrary nonnegative normalized weights. The chosen
display list itself is unconstrained, just as a top-m ranking normally is.
"""
from math import comb
from functools import lru_cache
import numpy as np


def validate(n,k,step):
    if not all(isinstance(x,(int,np.integer))for x in (n,k,step)) or k<1 or step<1 or n<1+(k-1)*step:
        raise ValueError('infeasible placement')


def count(n,k,step):
    if k==0:return 1
    m=n-(step-1)*(k-1)
    return comb(m,k)if m>=k else 0


@lru_cache(None)
def uniform(n,k,step):
    """Size-k placement marginals from exact integer counts, preserving ties."""
    validate(n,k,step)
    denom=count(n,k,step)
    mass=[]
    for i in range(n):
        a=max(0,i+1-step);b=max(0,n-i-step)
        mass.append(sum(count(a,h,step)*count(b,k-1-h,step)for h in range(k)))
    if sum(mass)!=k*denom:raise ArithmeticError('count')
    return tuple(v/denom for v in mass)


def logtable(x,k,step):
    """Prefix sums of products in log space. Final observation included or absent."""
    n=len(x)
    v=np.full((n+1,k+1),-np.inf);v[:,0]=0.
    for r in range(1,n+1):
        v[r,1:]=np.logaddexp(v[r-1,1:],x[r-1]+v[max(0,r-step),:-1])
    return v


def inclusion(x,k,step):
    """Log marginal for a member of a valid fixed-size subset, log weights x."""
    v=np.asarray(x,dtype=float)
    if v.ndim!=1 or not np.isfinite(v).all():raise ValueError('finite scores required')
    n=len(v)
    validate(n,k,step)
    if np.ptp(v)==0:
        a=np.asarray(uniform(n,k,step))
        return np.log(a,out=np.full_like(a,-np.inf),where=a>0)
    # A uniform additive shift cancels for subsets of fixed cardinality.
    v=v-v.max()
    L=logtable(v,k,step);R=logtable(v[::-1],k,step)
    i=np.arange(n)
    prefix=L[np.maximum(0,i-step+1),:k]
    suffix=R[np.maximum(0,n-step-i),k-1::-1]
    return v+np.logaddexp.reduce(prefix+suffix,axis=1)-L[n,k]


def top_recall(score,positive,budget):
    """Expected recall when all ties crossing the cutoff are broken uniformly."""
    s=np.asarray(score,float);y=np.asarray(positive)
    if y.dtype!=bool or s.shape!=y.shape or s.ndim!=1 or not y.any()or np.isnan(s).any()or not 0<budget<=len(y):
        raise ValueError('invalid scores or labels')
    last=np.partition(s,len(s)-budget)[len(s)-budget]
    above=s>last;ties=s==last
    q=(budget-above.sum())/ties.sum()
    return ((above&y).sum()+q*(ties&y).sum())/y.sum()


def prior_scores(score,margin=10,k=4,step=5):
    """Four ranking heads with no empirical design information."""
    s=np.asarray(score,float)
    if s.ndim!=1 or not np.isfinite(s).all()or not isinstance(margin,(int,np.integer))or margin<0:
        raise ValueError('finite epoch scores and nonnegative margin')
    n=len(s);m=n-2*margin;validate(m,k,step)
    v=np.full((n,4),-np.inf)
    use=slice(margin,n-margin)
    v[use,0]=np.log(k/m)
    v[use,1]=inclusion(np.zeros(m),k,step)
    v[use,2]=-np.logaddexp(0,np.log((m-k)/k)-s[use])if m>k else 0.
    v[use,3]=inclusion(s[use],k,step)
    return v


def unordered(x,g,t,n=100,k=4,margin=10,step=5):
    """Unordered test bag. Group ID and relative offsets are waveform calls only."""
    x=np.asarray(x,float);g=np.asarray(g);t=np.asarray(t)
    if x.shape!=g.shape or t.shape!=g.shape or x.ndim!=1 or not np.isfinite(x).all():raise ValueError('layout')
    ans=np.empty((len(x),4))
    ans[:,:2]=np.log(k/n)
    ans[:,2:]=-np.logaddexp(0,np.log((n-k)/k)-x[:,None])
    ok=np.zeros(len(g),bool)
    for v in np.unique(g):
        i=np.flatnonzero(g==v)
        if len(i)!=n or np.any(t[i]<0)or np.unique(t[i]).size!=n:continue
        u=i[np.argsort(t[i])]
        ok[u]=True
        ans[u]=prior_scores(x[u],margin,k,step)
    return ans,ok
