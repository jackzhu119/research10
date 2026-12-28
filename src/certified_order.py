"""A sufficient certificate for uniquely optimal unlabelled path recovery.

With r paths on n vertices, there are always n-r links between consecutive
windows. Their total lag cannot be less than the sum of the n-r smallest
candidate lags. If this prefix has a strict boundary and is a valid cover,
every different cover is strictly more costly. We also check all implied
overlaps of length >=4 against the full candidate set. The result is
conditional on the model. It supplies no between-path order and is NOT
a license to disregard other links in a safety audit.
"""
import numpy as np
from waveform_overlap import intervals
from multichannel_overlap import filter_edges


def fast_compatible(x):
    """Same additive float32 interval test. Index three consecutive differences.

    When a match is possible, each of the three differences must agree up
    to four rounding half-widths. Use twice that allowance for indexing,
    including rounding in the double-precision weighted projection. The
    candidate filter is never used as the final overlap test.
    """
    lo,hi=intervals(x)
    n,w=x.shape
    if n<2:return np.empty((0,3),np.int32)
    v=x.astype(float)
    radius=8*max(np.max(hi-v),np.max(v-lo))
    r=np.diff(v)
    # Dyadic coefficients. Normalization is immaterial to the verdict.
    a,b=1.4140625,1.732421875
    z=r[:,:-2]+a*r[:,1:-1]+b*r[:,2:]
    tol=radius*(1+a+b)
    ix=np.argsort(z[:,0])
    keys=z[ix,0]
    parts=[]
    for first in range(0,n,64):
        q=z[first:first+64,1:]
        left=np.searchsorted(keys,q-tol,'left')
        right=np.searchsorted(keys,q+tol,'right')
        i,s=np.nonzero(left<right)
        count=(right-left)[i,s]
        if not len(count):continue
        if count.sum()>30000000:raise ValueError('flat or highly repetitive inputs')
        h=np.repeat(np.arange(len(count)),count)
        j=ix[np.arange(len(h))+(left[i,s]-np.cumsum(count)+count)[h]]
        i=i[h]+first; d=s[h]+1
        keep=i!=j
        for k in range(3):
            keep&=np.abs(r[i,d+k]-r[j,k])<=radius
        if keep.any():
            parts.append(np.column_stack([i[keep],j[keep],d[keep]]))
    if not parts:return np.empty((0,3),np.int32)
    edges=np.concatenate(parts).astype(np.int32)
    return filter_edges(x,edges[np.argsort(edges[:,2])])


def certificate(n,edges,count,length=None,width=None):
    """Return a sufficient minimum-sum witness or a specific abstention."""
    e=np.asarray(edges)
    if not (isinstance(n,(int,np.integer)) and isinstance(count,(int,np.integer)) and 1<=count<=n):
        raise ValueError('vertex and component counts')
    if length is not None and (not isinstance(length,(int,np.integer)) or length*count!=n):
        raise ValueError('fixed size incompatible with count')
    if width is not None and (not isinstance(width,(int,np.integer)) or width<5):
        raise ValueError('sample width')
    if e.ndim!=2 or e.shape[1]!=3 or e.dtype.kind not in 'iu':
        raise ValueError('integer edge list')
    i,j,s=e.T
    if ((i<0)|(j<0)|(i>=n)|(j>=n)|(i==j)|(s<1)).any() or (width is not None and (s>width-4).any()):
        raise ValueError('invalid endpoints or lag')
    if int(s.max(initial=0))*n>=2**63:raise ValueError('clock overflow')
    g=np.full(n,-1,int);t=g.copy()
    def stop(reason):
        return dict(status=reason,cost=-1,group=np.full(n,-1,int),time=np.full(n,-1,int))
    k=n-count
    if len(e)<k:return stop('not_enough_links')
    chosen=e[np.argsort(s,kind='stable')]
    if 0<k<len(e) and chosen[k-1,2]==chosen[k,2]:return stop('tied_boundary')
    u,v,shift=chosen[:k].T
    if len(np.unique(u))<k or len(np.unique(v))<k:return stop('branch')
    dest=np.full(n,-1,int);dest[u]=v
    distance=np.zeros(n,int);distance[u]=shift
    starts=np.setdiff1d(np.arange(n),v)
    assert len(starts)==count
    paths=[]
    for a,h in enumerate(starts):
        current=h;clock=0;row=[]
        while current>=0:
            if g[current]>=0:return stop('cycle')
            g[current]=a;t[current]=clock;row.append(current)
            clock+=distance[current];current=dest[current]
        paths.append(row)
    if np.any(g<0):return stop('cycle')
    if length is not None and any(len(a)!=length for a in paths):return stop('size')
    if width is not None:
        all_edges=set(map(tuple,e.tolist()))
        for row in paths:
            for h,x in enumerate(row):
                for j0 in range(h+1,len(row)):
                    y=row[j0];lag=t[y]-t[x]
                    if lag>width-4:break
                    if (x,y,lag) not in all_edges:return stop('missing_intersection')
    return dict(status='certified',cost=int(shift.sum()),group=g,time=t)
