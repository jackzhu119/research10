"""S317. Two local independent reconstructions remove crossed batch effects.

In an s by t array of n=st distinct items, the vector observations are
 X_ij = z_ij + a_i + error,    Y_ij = z_ij + b_j + error.
Allow every batch vector and independent centered vector errors, arbitrary
covariance. For k>=1 with q=k+1<=min(s,t), the elementary coefficient
e_k(Z'PZ/n), P removing the grand mean, has an unbiased estimator exactly
invariant to the shifts in every realization. This condition is sufficient,
not asserted necessary. There is no requirement of random item sampling.
No two disjoint full reconstructions of all item contrasts can exist here:
each needs an observation on every item. That leaves only one per item,
and direct recovery up to one shift would require all those measurements
to share a single context, impossible when s,t>=2.

For each q-item subset construct two maps A,B recovering those signals
up to a common offset within each map. Use D_ij=X_ij-Y_ij, mean a_i-b_j.
All correcting D are on unselected cells. If an unused row r and column c
exist, take X_ij-D_ic and Y_ij+D_rj. The auxiliary cells never coincide.
The same helper can be used repeatedly within one map.

If all rows are used, there is exactly one selected item per row.
If all columns are used as well, the selection is a perfect matching.
Choose one edge (r,c) and assign X_rc to A and Y_rc to B. For all other
selected edges (i,j), use Y_ij+D_rj for A and X_ij-D_ic for B.
Their offsets are respectively a_r and b_c.
Otherwise take unused column h and one selected pivot (r,c).
For an edge with j=c use Y_ij in A and X_ij-D_ih+D_rh in B.
For an edge with j!=c use X_ij-D_ic in A and Y_ij+D_rj in B.
The offsets are b_c and a_r. The two auxiliary sets are disjoint by
uniqueness of the selected row of every item. If columns but not rows are
exhausted, transpose. This exhausts the cases and defines integer maps
with disjoint supports among the original 2n observations.

Take contrasts to the first of the q items separately within each map,
giving A0, B0. Now det((A0 W)(B0 W)') for stacked readings W has mean
the squared clean simplex determinant, since every minor in one map
is multiaffine in the original rows by Cauchy-Binet, and the two maps
for this subset are independent. Averages across subsets need no mutual
independence. Sum over subsets and divide by n^(k+1): the augmented
matrix [1 Z_S] for each k-set S of features has Gram determinant n times
the corresponding centered Gram minor. Uniform random subset sampling
independent of W is also unbiased after multiplying the average by
binom(n,k+1)/n^(k+1). With an incomplete sampled set, only the average
over that sampling is the full-panel target. High order can be unstable.
"""
from itertools import combinations
from math import comb
from functools import lru_cache
import numpy as np

def operators(s,t,ix):
    """Return maps to q reconstructed item responses from [X ; Y]."""
    ids=np.asarray(ix,int)
    q=len(ids);n=s*t
    if q<2 or q>min(s,t)or np.unique(ids).size!=q or ids.min()<0 or ids.max()>=n:
        raise ValueError('dimensions or selected items')
    i,j=np.divmod(ids,t)
    used_r=set(i.tolist());used_c=set(j.tolist())
    if len(used_c)==t and len(used_r)<s:
        a,b,branch=operators(t,s,j*s+i)
        remap=np.arange(n).reshape(s,t).T.ravel()
        v=np.r_[n+remap,remap]
        p=np.argsort(v)
        return a[:,p],b[:,p],'columns'
    A=np.zeros((q,2*n),np.int8);B=A.copy()
    def adjust(m,r,c,k):
        h=r*t+c
        m[h]+=k;m[h+n]-=k
    if len(used_r)<s:
        branch='spare'
        r=min(set(range(s))-used_r);c=min(set(range(t))-used_c)
        for l,h in enumerate(ids):
            A[l,h]=1;adjust(A[l],i[l],c,-1)
            B[l,h+n]=1;adjust(B[l],r,j[l],1)
    elif len(used_c)==t:
        branch='matching'
        r=i[0];c=j[0]
        A[0,ids[0]]=1;B[0,n+ids[0]]=1
        for l in range(1,q):
            A[l,n+ids[l]]=1;adjust(A[l],r,j[l],1)
            B[l,ids[l]]=1;adjust(B[l],i[l],c,-1)
    else:
        branch='rows'
        r=i[0];c=j[0];h=min(set(range(t))-used_c)
        for l,z in enumerate(ids):
            if j[l]==c:
                A[l,n+z]=1;B[l,z]=1
                adjust(B[l],i[l],h,-1);adjust(B[l],r,h,1)
            else:
                A[l,z]=1;adjust(A[l],i[l],c,-1)
                B[l,n+z]=1;adjust(B[l],r,j[l],1)
    return A,B,branch

def route(s,t,ix):
    a,b,h=operators(s,t,ix)
    assert not np.any(a.any(0)&b.any(0))
    return a[1:]-a[:1],b[1:]-b[:1],h

def plan(s,t,k,subsets=None):
    q=k+1;n=s*t
    if q>min(s,t)or k<1:raise ValueError('not guaranteed')
    if subsets is None:subsets=combinations(range(n),q)
    a=[];b=[]
    for v in subsets:
        if len(v)!=q:raise ValueError('wrong subset')
        u,w,_=route(s,t,v)
        a.append(u);b.append(w)
    if not a:raise ValueError('empty sample')
    scale=comb(n,q)/n**q
    return np.stack(a).astype(float),np.stack(b).astype(float),scale
def run_plan(W,prepared):
    """Contract the trial Gram; accepts arbitrary leading batch dimensions."""
    A,B,scale=prepared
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
    return scale*np.mean(z,axis=-1)

