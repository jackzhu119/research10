"""Sparse exact lag graphs for entire recordings. Equivalent acceptance to S379.

Do not assume original input order. An L-infinity ball over the first eight
adjacent differences is only a pre-index. Check every common sample increment.
"""
import numpy as np
from scipy.spatial import cKDTree


def edges(x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=2 or x.shape[1]<20 or not x.size or not np.isfinite(x).all():
        raise ValueError('finite matrix with at least 20 samples per row')
    n,h=x.shape
    scale=float(np.max(np.abs(x)))
    eps=8*np.finfo(np.float32).eps*scale
    if not scale:return np.empty((0,3),np.int32),True
    d=np.diff(x.astype(np.float64))
    left=d[:,:8].copy()
    possible=np.lib.stride_tricks.sliding_window_view(d,8,axis=1)[:,1:h//2+1,:]
    tree=cKDTree(left,leafsize=12)
    matched=[]
    for start in range(0,n,256):
        search=possible[start:start+256].reshape(-1,8)
        # Query radius increased by one representable float only in the
        # pre-index, preserving the original acceptance inequality below.
        bags=tree.query_ball_point(search,np.nextafter(float(eps),np.inf),p=np.inf)
        for z in np.flatnonzero(bags.astype(bool)):
            i=start+z//(h//2);step=z%(h//2)+1
            for j in bags[z]:
                if i==j:continue
                if np.max(abs(d[i,step:]-d[j,:-step]))<=eps:
                    matched.append((i,j,step))
    D=np.asarray(matched,dtype=np.int32).reshape(-1,3)
    if len(D):
        keys=D[:,0].astype(np.int64)*n+D[:,1]
        if len(np.unique(keys))!=len(keys):return np.empty((0,3),np.int32),True
    return D,False


def order_edges(e):
    a=np.asarray(e)
    if a.ndim!=2 or a.shape[1]!=3 or a.dtype.kind not in 'iu':raise ValueError('triples')
    return a[np.lexsort((a[:,2],a[:,1],a[:,0]))]


def replay(x,shuffle):
    if not np.array_equal(np.sort(shuffle),np.arange(len(x))):raise ValueError('permutation')
    E,ambiguous=edges(x[shuffle])
    E[:,:2]=shuffle[E[:,:2]]
    return order_edges(E),ambiguous


def expected(t,width):
    t=np.asarray(t)
    if t.ndim!=1 or t.dtype.kind not in 'iu'or (np.diff(t)<=0).any():
        raise ValueError('increasing sample indices')
    ends=np.searchsorted(t,t+width//2,side='right')
    i=np.arange(len(t))
    n=ends-i-1
    r=np.repeat(i,n)
    j=r+1+np.arange(len(r))-np.repeat(np.cumsum(n)-n,n)
    return np.column_stack((r,j,t[j]-t[r])).astype(np.int32)


def features(E,n,h):
    i,j,a=E.T
    return np.column_stack([np.bincount(j,minlength=n),np.bincount(i,minlength=n),
        np.bincount(j,a,minlength=n)/h,np.bincount(i,a,minlength=n)/h]).astype(np.float32)


def lags(E,n,h):
    x=np.full(n,h//2+1);y=x.copy()
    i,j,a=E.T
    np.minimum.at(x,i,a)
    np.minimum.at(y,j,a)
    return np.stack([x,y],axis=1)


def mismatch(G,A,width,n):
    def keys(d):
        i,j,h=d.astype(np.int64).T
        return (n*i+j)*width+h
    hit=np.intersect1d(keys(G),keys(A),assume_unique=True)
    return int(len(A)-len(hit)),int(len(G)-len(hit))
