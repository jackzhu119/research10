"""Exact raw contiguous overlaps. Never provide event labels to assembly."""
import ctypes
from functools import lru_cache
import numpy as np


@lru_cache(None)
def library(lib):
    f=ctypes.CDLL(str(lib)).exact_chain
    f.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
    f.restype=ctypes.c_int
    return f


def chain(epochs,lib,limit=400):
    x=np.asarray(epochs)
    if x.ndim!=2 or x.dtype!=np.int16 or x.size>2000000000:
        raise ValueError("Need native 16-bit samples")
    x=np.ascontiguousarray(x)
    n,w=x.shape
    if n<1 or not isinstance(limit,int)or limit<1 or w<=limit+279:raise ValueError("Short")
    v=np.empty((n,4),dtype=np.int32)
    if library(lib)(x.ctypes.data,n,w,limit,v.ctypes.data)!=0:raise ValueError("Invalid clips")
    nxt=v[:,0];prev=v[:,2]
    edges=np.flatnonzero(nxt>=0)
    mutual=edges[prev[nxt[edges]]==edges]
    assert np.array_equal(v[mutual,1],v[nxt[mutual],3])
    out=np.full(n,-1,np.int32)
    out[mutual]=nxt[mutual]
    heads=(prev==-1)
    seen=np.zeros(n,bool)
    groups=[]
    for start in np.flatnonzero(heads):
        r=[];i=start
        while i>=0 and not seen[i]:
            seen[i]=True
            r.append(i);i=out[i]
        if i==-1 and nxt[r[-1]]==-1:groups.append(r)
    return groups,out,v[:,1],int(((nxt==-2)|(prev==-2)).sum())


def match(q,expected,lib):
    g,nxt,lags,ambiguous=chain(q,lib)
    target=expected.reshape(-1,q.shape[0]//len(expected))
    if not np.array_equal(np.sort(target.ravel()),np.arange(len(q))):raise ValueError("Bad oracle")
    gold=np.full(len(q),-1)
    gold[target[:,:-1]]=target[:,1:]
    lookup={row[0]:i for i,row in enumerate(target)}
    found=[v for v in g if len(v)==target.shape[1]]
    right=[lookup[v[0]]for v in found if v[0]in lookup and np.array_equal(v,target[lookup[v[0]]])]
    return dict(seen=len(target),reconstructions=len(found),exact=len(right),contacts=int((nxt>=0).sum()),
         extra=int(((nxt>=0)&(nxt!=gold)).sum()),missing=int(((gold>=0)&(nxt!=gold)).sum()),
         ambiguous=ambiguous),np.asarray(found,dtype=int).reshape(-1,target.shape[1]),lags
