"""Audit sample reuse in an unordered batch of baseline-subtracted epochs.

No labels, clocks, group identifiers or channel templates are needed.
A candidate is a possible overlap under the specified float32 rounding
model, not a proof of common provenance. Use independent acquisition keys
for validation when available. Time still runs forward within each window.
"""
import numpy as np
from collections import deque


def intervals(x):
    u=np.asarray(x)
    if u.dtype!=np.float32 or u.ndim!=2 or u.shape[1]<5 or not np.isfinite(u).all():
        raise ValueError('one finite float32 row per single-sensor window, length >= 5')
    lo=np.nextafter(u,np.float32(-np.inf)).astype(float)
    hi=np.nextafter(u,np.float32(np.inf)).astype(float)
    if not(np.isfinite(lo).all()and np.isfinite(hi).all()):raise ValueError('float32 range')
    return (lo+u)*.5,(hi+u)*.5


def _dyadic(v):
    # A float32 rounding midpoint is always an integer multiple of 2^-150.
    n,d=float(v).as_integer_ratio()
    return n << (151-d.bit_length())


def _closed(a,b,c,d):
    return max(_dyadic(u)-_dyadic(v)for u,v in zip(a,d))<=min(_dyadic(u)-_dyadic(v)for u,v in zip(b,c))


def compatible(x):
    """Return (earlier row, later row, sample offset) for every supported edge.

    The same additive offset must belong to each interval [x_lo - y_hi,
    x_hi - y_lo]. Use closed bins; a half-way tie is conservatively allowed.
    Sorting the central first differences is only an index. Each retained
    pair is rechecked independently, including every shared sample. If
    rounded extremal endpoints coincide, compare exact dyadic integers.
    """
    lo,hi=intervals(x)
    n,w=x.shape
    if n<2:return np.empty((0,3),np.int32)
    v=x.astype(float)
    starts=v[:,1]-v[:,0]
    order=np.argsort(starts)
    starts=starts[order]
    # Two intervals each contribute two sample radii, plus conservative
    # allowance for floating point arithmetic on the index, never on verdicts.
    radius=8*max(np.max(hi-v),np.max(v-lo))
    c=v[:,2:w-2]-v[:,1:w-3]
    left=np.searchsorted(starts,c-radius,'left')
    right=np.searchsorted(starts,c+radius,'right')
    src,idx=np.nonzero(right>left)
    k=right[src,idx]-left[src,idx]
    if not len(k):return np.empty((0,3),np.int32)
    # Bounded batches for long recordings; the full overlap is checked below.
    if k.sum()>max(30000000,50*n*w):
        raise ValueError('excessive first-difference collisions, split by recording or inspect flat data')
    rep=np.repeat(np.arange(len(k)),k)
    dst=order[np.arange(len(rep))+(left[src,idx]-np.cumsum(k)+k)[rep]]
    row=src[rep];lag=idx[rep]+1
    mask=row!=dst
    row,dst,lag=row[mask],dst[mask],lag[mask]
    ix=np.argsort(lag)
    result=[]
    for q in range(0,len(ix),2048):
        z=ix[q:q+2048]
        i,j,t=row[z],dst[z],lag[z]
        h=np.arange(w-int(t.min()))
        ti=t[:,None]+h
        u=np.minimum(ti,w-1)
        dl=lo[i[:,None],u]-hi[j[:,None],h]
        dr=hi[i[:,None],u]-lo[j[:,None],h]
        L=np.max(dl,axis=1,where=ti<w,initial=-np.inf)
        R=np.min(dr,axis=1,where=ti<w,initial=np.inf)
        ok=L<R
        for z0 in np.flatnonzero(L==R):
            a,b,s=i[z0],j[z0],t[z0]
            ok[z0]=_closed(lo[a,s:],hi[a,s:],lo[b,:-s],hi[b,:-s])
        if ok.any():result.append(np.column_stack((i[ok],j[ok],t[ok])))
    return np.concatenate(result).astype(np.int32) if result else np.empty((0,3),np.int32)


def partition(n,edges):
    """Infer connected components with unique relative coordinates or abstain."""
    adj=[[]for _ in range(n)]
    for i,j,s in edges:
        if i==j or not (0<=i<n and 0<=j<n and s>=1):raise ValueError('edge')
        adj[i].append((int(j),int(s)))
        adj[j].append((int(i),-int(s)))
    group=np.full(n,-1,np.int32)
    clock=np.full(n,-1,np.int64)
    g=0
    for root in range(n):
        if group[root]>=0:continue
        offset={root:0};q=deque([root]);ok=True
        while q:
            i=q.popleft()
            for j,s in adj[i]:
                t=offset[i]+s
                if j in offset:
                    if t!=offset[j]:ok=False
                else:
                    offset[j]=t;q.append(j)
        ix=list(offset)
        group[ix]=g;g+=1
        if ok and len(set(offset.values()))==len(ix):
            t=np.array(list(offset.values()),np.int64)
            clock[ix]=t-t.min()
    return group,clock
