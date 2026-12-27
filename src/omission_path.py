"""S545. Multiple target omissions under a fixed-radius symmetric deletion.

When every target y loses r preceding and r following non-targets, all
deletions are disjoint, and the original two endpoints are present, the
number of grid intervals between consecutive surviving rows is

    d_i / delta = 1 + r (y_i + y_{i+1}).

Each deleted row belongs to the left or the right surviving target.
The recurrence y_{i+1} = (d_i / delta - 1)/r - y_i identifies the path
given an endpoint. Below no tolerance is used. On real timings order all
possible sites by the change in minimum residual cost if forced to be
positive rather than negative. Endpoints fixed negative. Unknown grid
scale estimated by median lag, appropriate when most intervals are ordinary.
"""
import numpy as np


def retain(y,r=3):
    a=np.asarray(y)
    if a.ndim!=1 or a.dtype!=bool or not isinstance(r,(int,np.integer)) or r<1:
        raise ValueError('binary mask and radius')
    k=np.flatnonzero(a)
    if not len(k)or k[0]<=r or k[-1]+r>=len(a)-1 or np.any(np.diff(k)<2*r+1):
        raise ValueError('overlap or endpoint removal')
    out=np.ones(len(a),bool)
    for j in range(1,r+1):out[k-j]=out[k+j]=False
    assert out.sum()==len(a)-2*r*len(k)and out[a].all()
    return out


def _forward(cost,k):
    b,m=cost.shape[:2]
    a=np.full((b,m+1,k+1,2),np.inf)
    a[:,0,0,0]=0.
    for j in range(m):
        z=a[:,j,:,:,None]+cost[:,j,None,:,:]
        p=z.min(axis=2)
        a[:,j+1,:,0]=p[:,:,0]
        a[:,j+1,1:,1]=p[:,:-1,1]
    return a


def energy(times,k=4,r=3):
    """Input times in any common units per row. Return two min-marginal costs."""
    x=np.asarray(times)
    if x.ndim!=2 or x.dtype.kind not in 'iuf' or not np.isfinite(x).all()or not np.all(x[:,1:]>x[:,:-1]):
        raise ValueError('chronological rows')
    if not isinstance(k,(int,np.integer)) or not 0<k<=x.shape[1]-2 or not isinstance(r,(int,np.integer))or r<1:
        raise ValueError('count or radius')
    gap=np.diff(x.astype(float),axis=1)
    unit=np.median(gap,axis=1)
    if np.any(unit<=0):raise ValueError('resolution')
    step=1+r*np.array([[0.,1.],[1.,2.]])
    # Multiply the dimensionless sum of squares by unit**2 before
    # accumulation. Dyadic half-ticks and integer clocks retain exact ties.
    c=(gap[:,:,None,None]-unit[:,None,None,None]*step)**2
    L=_forward(c,k);R=_forward(c[:,::-1],k)[:,::-1]
    m0=(L[:,:,:,0]+R[:,:,::-1,0]).min(2)
    m1=(L[:,:,1:,1]+R[:,:,:0:-1,1]).min(2)
    return np.stack([m0,m1],axis=-1)/(unit[:,None,None]**2)


def contrast(times,k=4,r=3):
    z=energy(times,k,r)
    return z[:,:,0]-z[:,:,1]


def solve(groups,times,n,k):
    """No access to retained identities, ground truth or true row order."""
    groups=np.asarray(groups);times=np.asarray(times)
    if groups.ndim!=1 or groups.shape!=times.shape:raise ValueError('paired inputs')
    out=np.zeros(len(groups));used=np.zeros(len(groups),bool)
    picks=[]
    valid=np.flatnonzero(np.bincount(groups)==n)
    for h in valid:
        rows=np.flatnonzero(groups==h)
        if np.any(times[rows]<0)or np.unique(times[rows]).size!=n:continue
        picks.append(rows[np.argsort(times[rows])])
    if picks:
        ix=np.stack(picks)
        out[ix]=contrast(times[ix],k);used[ix]=True
    return out,used
