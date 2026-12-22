"""Chebyshev registration of two ordered clocks with a limited missing-event model.

For increasing x, a line fits all vertical strips |y_i-a-b*x_i|<=r iff
the corresponding half planes in (a,b) intersect. Helly's theorem in the
plane reduces this to all triples. On i<j<k, the deviation of y_j from
the endpoint chord is the middle error minus a convex combination of the
endpoint errors, so each triple needs r >= |deviation|/2. Equality is attained
on that triple by shifting the chord toward the middle point by half the
deviation. At the overall maximum this same line is forced by the active
triple and therefore fits the other observations as well. The slope is
strictly positive for increasing data. This is classical Chebyshev regression.
"""
from functools import lru_cache
from dataclasses import dataclass
from itertools import combinations
import numpy as np

@lru_cache(maxsize=12)
def triples(n):
    return np.array(list(combinations(range(n),3)),int).T

@dataclass(frozen=True)
class Fit:
    error:float
    intercept:float
    slope:float
    witness:tuple

def ordered(x):
    v=np.asarray(x,dtype=float)
    if v.ndim!=1 or len(v)<3 or not np.isfinite(v).all() or not np.all(np.diff(v)>0):
        raise ValueError('Need at least three ordered finite times')
    return v

def fit(x,y):
    x=ordered(x);y=ordered(y)
    if len(x)!=len(y):raise ValueError('Different lengths')
    i,j,k=triples(len(x))
    b=(y[k]-y[i])/(x[k]-x[i])
    dev=(y[j]-y[i]-(x[j]-x[i])*b)/2
    u=int(np.argmax(abs(dev)))
    a=y[i[u]]-b[u]*x[i[u]]+dev[u]
    return Fit(abs(dev[u]),a,b[u],(i[u],j[u],k[u]))

def alternatives(n,m):
    if m==n:
        a,b=np.where(~np.eye(n,dtype=bool))
    elif m==n+1:
        a=np.full(m,-1,int);b=np.arange(m)
    else:raise ValueError('Expected equal lengths or one missing first-stream event')
    return np.column_stack([a,b])

def omit(size,deleted):
    v=np.arange(size)
    return v[v!=deleted]

def bound(x,y,ab):
    """Worst endpoint-anchored triple is a lower bound valid for every fit."""
    def intervals(v,indices):
        j=np.arange(len(v))
        if (indices<0).all():return v[None,:]-v[0]
        grid=j[None,:-1]+(j[None,:-1]>=indices[:,None])
        w=v[grid]
        return w-w[:,:1]
    a=intervals(x,ab[:,0]);b=intervals(y,ab[:,1])
    return np.max(np.abs(b-a*(b[:,-1]/a[:,-1])[:,None]),axis=1)/2

def register(x,y):
    """Best full-cardinality map, best different map, number evaluated.

    Equal sizes imply one full alignment. Challenger omits distinct positions
    so that it changes at least one pairing. With a single missing x, the
    challenger has the same cardinality as the returned best map.
    """
    x,y=ordered(x),ordered(y)
    if min(len(x),len(y))<4:raise ValueError('Too few events to challenge')
    n,m=len(x),len(y);ab=alternatives(n,m)
    scale=max(np.abs(x).max(),np.abs(y).max(),1.)
    eps=256*np.finfo(float).eps*scale
    lower=bound(x,y,ab)
    k=1 if m==n else 2;top=[];used=0
    for idx in np.argsort(lower,kind='stable'):
        if len(top)>=k and lower[idx]>top[-1][0].error+eps:break
        i,j=ab[idx]
        v=fit(x[omit(n,i)],y[omit(m,j)])
        used+=1
        if lower[idx]>v.error+eps:raise ArithmeticError('Invalid lower bound')
        top.append((v,(int(i),int(j))))
        top=sorted(top,key=lambda z:z[0].error)[:k]
    if n==m:top=[(fit(x,y),(-1,-1))]+top
    best,other=top
    decisive=other[0].error>best[0].error+eps
    return best,other,decisive,used,len(ab)
