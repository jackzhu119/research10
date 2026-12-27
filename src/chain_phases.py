"""S511. Recover interlaced chains of sampled temporal-bin observations.

The waveform is the only input. An interval between adjacent float32 midpoints
models storage of a single rounded number. Closed endpoints allow exact ties.
A matched pair establishes compatibility only, never proof of a shared source.
"""
from itertools import permutations
from math import factorial
from typing import NamedTuple
import numpy as np
from interval_integral import projection


class Call(NamedTuple):
    status:str
    p:int
    q:int
    possibilities:int
    edges:np.ndarray
    path:np.ndarray
    margin:float


def bounds(x):
    a=np.asarray(x,dtype=np.float32)
    if a.ndim<1 or not np.isfinite(a).all():raise ValueError('finite data only')
    lo=np.nextafter(a,np.float32(-np.inf)).astype(float)
    hi=np.nextafter(a,np.float32(np.inf)).astype(float)
    if not np.isfinite(lo).all()or not np.isfinite(hi).all():raise ValueError('end of numeric range')
    return (lo+a)/2,(hi+a)/2


def feasible(al,au,bl,bu):
    """Existence of a positive scalar k and intercept per column b_c.

    For every channel and pair of rows (i,j) the intersection of possible
    intercepts requires k*(al_i-au_j) <= bu_i-bl_j.
    The condition is also sufficient because every intercept is one-dimensional.
    """
    A=al[:,None,:]-au[None,:,:]
    B=bu[:,None,:]-bl[None,:,:]
    upper=A>0
    lower=A<0
    # Require informative variation in both fragments.
    if not upper.any()or not (B<0).any()or ((A>=0)&(B<0)).any():return False
    # The strict positivity condition cannot be relaxed when the upper bound is zero.
    u=np.min(B[upper]/A[upper])
    if u<=0:return False
    l=np.max(B[lower]/A[lower])
    return bool(l<=u)


def screen(al,au,bl,bu):
    """Only remove pairs that already violate the inequalities on a 3-row subproblem.
    No cosine cutoff. Every remaining candidate still undergoes the full test.
    """
    n=len(al)
    L=np.zeros((n,n));U=np.full_like(L,np.inf)
    for t,s in [(1,0),(0,1),(2,0),(0,2)]:
        a=al[:,t,0]-au[:,s,0]
        b=bu[:,t,0]-bl[:,s,0]
        av=a[:,None]
        div=np.divide(b[None,:],av,out=np.zeros_like(L),where=av!=0)
        np.minimum(U,div,out=U,where=av>0)
        np.maximum(L,div,out=L,where=av<0)
        U[(av==0)&(b[None,:]<0)]=-np.inf
    np.fill_diagonal(U,-np.inf)
    return np.nonzero((U>=L)&(U>0))


def matches(x):
    lo,hi=bounds(x)
    T=x.shape[1]
    edges=[]
    for lag in range(1,T//2+1):
        al,au=lo[:,lag:],hi[:,lag:]
        bl,bu=lo[:,:-lag],hi[:,:-lag]
        ii,jj=screen(al,au,bl,bu)
        for i,j in zip(ii,jj):
            if feasible(al[i],au[i],bl[j],bu[j]):edges.append((i,j,lag))
    return np.asarray(edges,dtype=np.int32).reshape(-1,3)


def chains(n,edges):
    if len(edges)==0:return 'no_edges',0,[]
    p=int(edges[:,2].min())
    a,b=edges[edges[:,2]==p,:2].T
    if len(np.unique(a))<len(a)or len(np.unique(b))<len(b):return 'branch',p,[]
    link=np.full(n,-1,int)
    link[a]=b
    start=np.ones(n,bool);start[b]=False
    cc=[]
    order=np.full(n,-1,int);which=order.copy()
    for root in np.flatnonzero(start):
        items=[];i=root
        while i!=-1:
            if order[i]>=0:return 'cycle',p,[]
            order[i]=len(items);which[i]=len(cc)
            items.append(i);i=link[i]
        cc.append(np.asarray(items,int))
    if (order<0).any():return 'cycle',p,[]
    if np.ptp([len(a)for a in cc])>1:return 'unbalanced',p,cc
    i,j,s=edges.T
    if (which[i]!=which[j]).any()or np.any((order[j]-order[i])*p!=s):return 'conflict',p,cc
    if len(cc)>p:return 'sub_bin',p,cc
    return 'ok',p,cc


def interleave(cc,seq):
    return np.array([cc[k][t]for t in range(max(map(len,cc)))for k in seq if t<len(cc[k])])


def align(x,p,cc):
    q=len(cc)
    if q==1:return 1,cc[0],np.nan
    t=x.shape[1]
    op,_=projection(np.arange(t+1)*q,p)
    z=op@x.astype(float)
    z=(z-z.mean(1,keepdims=True)).reshape(len(z),z.shape[1],-1)
    def unit(y):
        w=(y-y.mean(1,keepdims=True)).reshape(len(y),-1)
        d=np.linalg.norm(w,axis=1,keepdims=True)
        return np.divide(w,d,out=np.zeros_like(w),where=d>0)
    left=unit(z[:,1:]);right=unit(z[:,:-1])
    lengths=np.array(list(map(len,cc)))
    top=np.flatnonzero(lengths>lengths.min())
    rest=np.flatnonzero(lengths==lengths.min())
    nchoices=factorial(len(top))*factorial(len(rest))
    # We only need sums on the q x q collapsed links. The closing transition
    # takes us to the next level in the first chain.
    cross=np.zeros((q,q));wrap=np.zeros((q,q))
    for i,A in enumerate(cc):
        for j,B in enumerate(cc):
            if i==j:continue
            h=min(len(A),len(B))
            cross[i,j]=np.einsum('ij,ij->',left[A[:h]],right[B[:h]])
            h=min(len(A),len(B)-1)
            wrap[i,j]=np.einsum('ij,ij->',left[A[:h]],right[B[1:1+h]])
    winner=None;best=second=-np.inf
    for a in permutations(top):
        for b in permutations(rest):
            seq=a+b
            value=sum(cross[i,j]for i,j in zip(seq,seq[1:]))+wrap[seq[-1],seq[0]]
            if value>best:
                winner=seq
                second=best;best=value
            elif value>second:second=value
    if best==second:return nchoices,None,0.
    return nchoices,interleave(cc,winner),best-second if nchoices>1 else np.nan


def solve(tensor):
    x=np.asarray(tensor)
    if x.ndim!=3 or len(x)<2 or not 6<=x.shape[1]<=16 or x.shape[2]<1:
        raise ValueError('expected two or more arrays of six to sixteen bins')
    if x.dtype!=np.float32:raise ValueError('preserve original float32 storage')
    e=matches(x)
    status,p,c=chains(len(x),e)
    h=0;path=None;margin=np.nan
    if status=='ok':
        h,path,margin=align(x,p,c)
        if path is None:status='tie'
    if path is None:path=np.full(len(x),-1)
    return Call(status,p,len(c),h,e,path.astype(np.int32),margin)
