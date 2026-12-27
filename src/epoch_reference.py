"""Independent timing reference from exact non-Pz values in consecutive epochs."""
import numpy as np


def adjacent(x):
    """Recover all exact ordered lags in adjacent rows. No sampling prior."""
    x=np.asarray(x)
    if x.ndim!=3 or len(x)<1 or x.shape[1]<5 or x.shape[2]<1 or not np.isfinite(x).all():
        raise ValueError('finite epochs [events, samples, channels]')
    n,w,_=x.shape
    # Probe first scalar. Confirm complete equality across all times and sensors.
    i,d=np.nonzero(x[:-1,1:w-3,0]==x[1:,0,0][:,None]);d+=1
    count=np.zeros(n-1,int);lag=np.zeros(n-1,int)
    for k in np.unique(d):
        ids=i[d==k]
        for step in range(0,len(ids),128):
            ix=ids[step:step+128]
            a=x[ix,k:]
            ok=(a==x[ix+1,:w-k]).all(axis=(1,2))&(a[:,1:]!=a[:,:-1]).any(axis=(1,2))
            count[ix[ok]]+=1;lag[ix[ok]]=k
    lag[count!=1]=-1
    return lag,count


def complete(x,labels):
    """Check composed edges against all available values of all channels."""
    n,w,_=x.shape
    labels=np.asarray(labels)
    if labels.shape!=(n,) or not np.issubdtype(labels.dtype,np.integer) or np.any(np.diff(labels)<0):
        raise ValueError('ordered integer group labels')
    lag,hits=adjacent(x)
    same=labels[:-1]==labels[1:]
    times=np.full(n,-1,dtype=np.int64)
    for g in np.unique(labels):
        ix=np.flatnonzero(labels==g)
        diff=lag[ix[:-1]]
        if (diff>=1).all():
            times[ix]=np.r_[0,np.cumsum(diff)]
    valid=times>=0
    counts=0;values=0;errors=0
    for step in range(1,n):
        delta=times[step:]-times[:-step]
        row=valid[step:]&valid[:-step]&(labels[step:]==labels[:-step])&(delta<w)
        if not row.any():break
        idx=np.flatnonzero(row)
        for d in np.unique(delta[idx]):
            ii=idx[delta[idx]==d]
            for k in range(0,len(ii),192):
                a=ii[k:k+192]
                check=x[a,d:]==x[a+step,:w-d]
                counts+=len(a)
                values+=check.size
                errors+=np.count_nonzero(~check)
    metrics=dict(internal=len(same[same]),unique_internal=np.sum(same&(hits==1)),
        ambiguous=np.sum(same&(hits>1)),missing=np.sum(same&(hits==0)),complete_epochs=valid.sum(),
        boundaries=np.sum(~same),matched_boundaries=np.sum((~same)&(hits>=1)),
        composed_edges=counts,composed_scalars=values,unequal_scalars=errors)
    return times,lag[same],metrics


def bins():
    """Twelve nominal 50 ms bins after the 50-sample reference at 250 Hz."""
    return 50+np.rint(np.arange(13)*12.5).astype(int)


def preserve(x,seed):
    """Independently permute each epoch within each fixed averaging interval.

    Use the same rearrangement for every sensor in that epoch. The two long
    unused margins, including the first 50 samples, remain distinct strata.
    """
    if x.ndim not in (2,3) or x.shape[1]<200:raise ValueError('window width')
    rng=np.random.default_rng(seed)
    y=np.empty_like(x);edges=np.r_[0,bins(),x.shape[1]]
    for i,j in zip(edges,edges[1:]):
        row=np.argsort(rng.random((len(x),j-i)),axis=1)
        y[:,i:j]=x[np.arange(len(x))[:,None],row+i]
    return y


def features(x):
    if x.ndim!=3 or x.shape[1]<200 or x.shape[2]!=8:raise ValueError('expected eight named channels')
    z=bins()
    a=np.stack([np.mean(x[:,i:j],axis=1,dtype=np.float64)for i,j in zip(z,z[1:])],axis=1)
    a-=x[:,:50].mean(axis=1,keepdims=True,dtype=np.float64)
    return (a-a.mean(2,keepdims=True)).reshape(len(x),-1)
