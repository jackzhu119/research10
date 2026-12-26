"""Label-equivariant averaging over witness choices for crossed simplexes."""
import numpy as np
from itertools import combinations,product
from math import comb
from crossed_simplex import route
from functools import lru_cache
def alternatives(s,t,ix):
    """Permutations here change auxiliary choices only, not the measured data."""
    n=s*t;q=len(ix)
    ids=np.asarray(ix,int)
    i,j=np.divmod(ids,t)
    avgr=sorted(set(range(s))-set(i.tolist()))
    avgc=sorted(set(range(t))-set(j.tolist()))
    # When both dimensions have slack the pivot is not used.
    shifts=range(1) if avgr and avgc else range(q)
    for r,c in product(avgr or [0],avgc or [0]):
        h=np.arange(s);v=np.arange(t)
        h[0],h[r]=r,0
        v[0],v[c]=c,0
        dest=(h[:,None]*t+v[None,:]).ravel()
        for g in shifts:
            a,b,_=route(s,t,np.roll(dest[ids],g))
            w=np.r_[dest,dest+n]
            yield a[:,w],b[:,w]

@lru_cache(None)
def balanced(s,t,k):
    n=s*t;q=k+1
    A=[];B=[];weight=[]
    for ix in combinations(range(n),q):
        bank=list(alternatives(s,t,ix))
        for a,b in bank:
            A.append(a);B.append(b);weight.append(1/len(bank))
    return np.stack(A).astype(float),np.stack(B).astype(float),np.asarray(weight)/n**q
def balanced_estimate(W,op):
    A,B,w=op
    assert W.shape[-2]==A.shape[-1]
    k=A.shape[1]
    if W.shape[-1]<k:return np.zeros(W.shape[:-2])
    if W.shape[-1]>W.shape[-2]:
        G=W@W.swapaxes(-1,-2)
        h=(A@G[...,None,:,:])@B.swapaxes(-1,-2)
    else:
        a=A@W[...,None,:,:];b=B@W[...,None,:,:]
        h=a@b.swapaxes(-1,-2)
    if k==1:z=h[...,0,0]
    elif k==2:z=h[...,0,0]*h[...,1,1]-h[...,1,0]*h[...,0,1]
    else:z=np.linalg.det(h)
    return z@w

