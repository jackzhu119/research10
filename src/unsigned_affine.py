"""Exact least squares from two unlabelled unsigned velocities on a short prefix."""
from itertools import product
from functools import lru_cache
import numpy as np

def check(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.shape!=y.shape or x.ndim!=3 or x.shape[2]!=2 or not 2<=x.shape[1]<=8:
        raise ValueError('Expected batches of 2 to 8 ticks, on two axes')
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Invalid prefix')
    return x,y

def signed(x,y):
    x,y=check(x,y)
    mx=x.mean(1);my=y.mean(1)
    dx=x-mx[:,None]
    dot=(dx*(y-my[:,None])).sum(1)
    den=(dx*dx).sum(1)
    g=np.maximum(0,np.divide(dot,den,out=np.zeros_like(den),where=den>0))
    b=my-g*mx
    return g,b,((y-x*g[:,None]-b[:,None])**2).sum((1,2))

@lru_cache(maxsize=8)
def exchanges(t):
    return np.array(list(product((False,True),repeat=t)),bool)[None,:,:,None]

def magnitude(x,y,unordered=True):
    """Positive orientation and a constant affine map per axis. No time or target arguments."""
    x,y=check(x,y)
    if (y<0).any():raise ValueError('Use absolute measurements')
    n,t,_=x.shape
    if unordered:
        y=np.sort(y,axis=-1)
        y=np.where(exchanges(t),y[:,None,:,::-1],y[:,None])
    else:y=y[:,None]
    m=y.shape[1]
    order=x.argsort(1,kind='stable')
    v=np.take_along_axis(y,order[:,None],axis=2)
    u=np.take_along_axis(x,order,axis=1)
    mx=u.mean(1)
    z=u-mx[:,None]
    sj=z.sum(1)
    denom=(z*z).sum(1)
    def differences(q):
        cumulative=np.cumsum(q,axis=2)
        return cumulative[:,:,[-1]]-2*np.concatenate([np.zeros((n,m,1,2)),cumulative],axis=2)
    center=differences(v)/t
    dot=differences(z[:,None]*v)-sj[:,None,None]*center
    den=denom[:,None,None]
    gain=np.maximum(0,np.divide(dot,den,out=np.zeros_like(dot),where=den>0))
    loss=(v*v).sum(2,keepdims=True)-t*center**2-gain**2*den
    # Minimize over the sorted polarity changes on each axis, then over assignments.
    threshold=loss.argmin(axis=2)
    sample=np.arange(n)[:,None]
    axes=np.arange(2)[None]
    ids=np.take_along_axis(loss,threshold[:,:,None,:],axis=2).squeeze(2).sum(-1).argmin(1)
    cut=threshold[sample,ids[:,None],axes]
    idx=(sample,ids[:,None],cut,axes)
    g=gain[idx];b=center[idx]-g*mx
    yhat=abs(x*g[:,None]+b[:,None])
    if unordered:yhat=np.sort(yhat,axis=-1)
    target=np.sort(y[:,0],axis=-1) if unordered else y[:,0]
    cost=((target-yhat)**2).sum((1,2))
    np.testing.assert_allclose(cost,loss[idx].sum(-1),rtol=1e-7,atol=1e-8+1e-11*np.max(y)**2)
    return g,b,cost
