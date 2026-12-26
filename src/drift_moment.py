"""S303. A collision-free projection for trial signals with repeat-specific drift.

Each observation is a vector over K items. Remove its mean over items.
Y_{i,r}=mu_i+b_r+E_{i,r}. Trial i=1..T and repetition r=1..R.
The target is F of the trial-by-item mean panel in S296. Errors have
arbitrary distributions independent across trial x repetition cells,
common mean zero, any dependence among items. Nuisances b_r are arbitrary,
even data-dependent if additive. All products use five DISTINCT cells
after expansion. The rule cancels drift identically, not in expectation
over an assumed drift distribution. See drift_geometry for derivation.
"""
import numpy as np
from itertools import permutations,product,combinations
from collections import Counter
from functools import lru_cache
from math import prod

def falling(r,k):return prod(range(r-k+1,r+1))if k<=r else 0
def factors(t):
    if t<3:raise ValueError('need three rows')
    u=1/(t-2)
    return np.array([1.,(6-4*u+u/(t-1))/10,(6-8*u+2*u*u)/15])
def mass(t,r):
    return np.array([falling(r,5),10*falling(r,4),15*falling(r,3)])*factors(t)

# Slot 0 and 1 share item j. Slots 2..4 share item l.
weights=(3,3,-2,-2,-2)
edges=list(combinations(range(5),2))
def split(pair,c):
    a,b=pair
    rest=[i for i in range(5)if i not in pair]
    if c[a]==c[b] or len({c[i]for i in rest})<3:return None
    at={c[i]:i for i in rest}
    if c[a]not in at:a,b=b,a
    if c[a]not in at:return (a,b,*rest),0
    first=at[c[a]];rest.remove(first)
    if c[b]not in at:return (a,b,first,*rest),1
    second=at[c[b]];rest.remove(second)
    return (a,b,first,second,*rest),2

def expansion(t,pair,c):
    """For a given two/three slot split and assignment of occurrences,
    return (two-slot subset or None for equal rows, coefficient).
    """
    q=split(pair,c)
    if q is None:return
    (a,b,f,g,h),k=q
    yield pair,1.
    u=1/(t-2)
    if k==1:
        yield (g,h),u
        yield (a,f),u/(t-1)
        yield None,-t*u
    if k==2:
        yield (f,h),u
        yield (g,h),u
        yield (a,f),u*u
        yield (b,g),u*u
        yield None,-t*(t-1)*u*u

def canonical(c,pair):
    # Return a small table key and ordered occurrences.
    if pair is None:
        return 3,tuple(sorted(c[:2])+sorted(c[2:]))
    left=sorted(pair);right=[j for j in range(5)if j not in pair]
    x=sum(i<2 for i in left)
    if x==2:return 0,tuple(sorted(c[:2])+sorted(c[2:]))
    if x==1:return 1,(c[left[0]],c[left[1]],c[right[0]],*sorted([c[right[1]],c[right[2]]]))
    return 2,(*sorted([c[i]for i in left]),c[right[-1]],*sorted(c[:2]))

@lru_cache(None)
def coefficients(t,r,profile=-1):
    """profile -1 uses all valid occupancy patterns. 0 is the distinct U."""
    normalizer=mass(t,r)
    z=normalizer.sum()if profile==-1 else normalizer[profile]
    if z<=0:raise ValueError('no informative collision-free arrangement')
    a=np.zeros([4]+[r]*5)
    for c in product(range(r),repeat=5):
        counts=Counter(c)
        if max(counts.values())>2 or profile!=-1 and len(counts)!=5-profile:continue
        for pair in edges:
            q=(weights[pair[0]]+weights[pair[1]])/6
            for f,b in expansion(t,pair,c):
                k,h=canonical(c,f)
                a[(k,*h)]+=q*b
    return a/(z*t*t)

def drift_fifth(x,profile=-1):
    """Input (...,R,T,K). Efficient for R<=5. No fifth-order signal tensor."""
    x=np.asarray(x,float)
    r,t,k=x.shape[-3:]
    if k<3 or r<3 or t<3:raise ValueError('panel dimensions')
    if r>8:raise ValueError('use small subsets or a blocked implementation')
    w=coefficients(t,r,profile)
    # K coordinates can be arbitrarily correlated within one cell.
    # Both centerings commute with projection and the row one is redundant.
    x=x-x.mean(-1,keepdims=True)
    x=x-x.mean(-2,keepdims=True)
    shape=x.shape[:-3]
    x=x.reshape(-1,r,t,k)
    # Products V2,V3 are summed over item before trial. D is the
    # diagonal of the feature cross-product. All work linear in T.
    v2=np.einsum('natj,nbtj->nabt',x,x)
    v3=np.einsum('natj,nbtj,nctj->nabct',x,x,x)
    m=r*r;h=m*r;n=len(x)
    v2=v2.reshape(n,m,t);v3=v3.reshape(n,h,t)
    ans=((v2.sum(-1)@w[0].reshape(m,h))*v3.sum(-1)).sum(-1)
    ans+=((w[3].reshape(m,h)@v3)*v2).sum((1,2))
    d=np.einsum('natj,nbtj->nabj',x,x).reshape(n,m,k)
    # f has indices a,b,c where a is the unpaired item in the triple.
    f=(x.reshape(n,r*t,k)@d.swapaxes(-1,-2)).reshape(n,r,t,m).transpose(0,3,1,2)
    ans+=((w[2].reshape(m*r,m)@v2)*f.reshape(n,h,t)).sum((1,2))
    # For a mixed pair, sum the inner products of two K by K matrices.
    A=x.transpose(0,1,3,2).reshape(n,r*k,t)
    g=(A@A.swapaxes(-1,-2)).reshape(n,r,k,r,k).transpose(0,1,3,2,4).reshape(n,m,k*k)
    pairs=x[:,:,None]*x[:,None,:]
    B=pairs.reshape(n,m,t,k).transpose(0,2,1,3).reshape(n,t,m*k)
    j=(A@B).reshape(n,r,k,m,k).transpose(0,1,3,2,4).reshape(n,h,k*k)
    ans+=((w[1].reshape(m,h)@j)*g).sum((1,2))
    return ans.reshape(shape)
