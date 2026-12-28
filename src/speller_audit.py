"""S585–586. Offline scoring primitives for repeated flash layouts.

A fixed event offset b has the same effect as a candidate offset G.T @ b
when all decisions share the same incidence G. For z[r,i] = s[r,i]+u[r]+d[i],
subtracting the mean of every column (optionally also row centering) exactly
removes d. This is an offline comparison on multiple commands with scores
already fixed. It also removes genuine between-candidate differences in the
mean. It is not a single-query decoder and is not protected against a
command-specific nuisance d[r,i].
"""
import numpy as np


def aggregate(z,incidence,k):
    A=np.asarray(incidence)
    s=np.asarray(z)
    if (A.ndim!=2 or s.shape[-1]!=len(A) or not (0<k<=len(A)) or
        not np.isin(A,[0,1]).all() or not np.isfinite(s).all()):raise ValueError('incidence')
    n=A[:k].sum(0)
    if n.min()<=0 or np.ptp(n):raise ValueError('unbalanced exposures')
    return s[...,:k]@A[:k]


def top(x,y,prefer=None):
    a=np.asarray(x)
    y=np.asarray(y)
    if a.ndim!=2 or len(y)!=len(a) or not np.isfinite(a).all()or y.dtype.kind not in 'iu':
        raise ValueError('one truth index per decision')
    if y.min()<0 or y.max()>=a.shape[1]:raise ValueError('out-of-panel target')
    support=np.ones_like(a,bool)
    if prefer is not None:
        b=np.broadcast_to(prefer,a.shape)
        if not np.isfinite(b).all():raise ValueError('prior')
        support=b==b.max(1,keepdims=True)
    win=support&(a>=np.where(support,a,-np.inf).max(1,keepdims=True)-1.e-10)
    return win[np.arange(len(a)),y]/win.sum(1)


def center(z):
    s=np.asarray(z,float)
    if s.ndim!=2 or len(s)<2 or not np.isfinite(s).all():raise ValueError('multiple commands')
    a=s-s.mean(0)
    return a-a.mean(1,keepdims=True)


def margins(z,y):
    i,j=np.triu_indices(len(y),1)
    keep=y[i]!=y[j];i=i[keep];j=j[keep]
    p,q=y[i],y[j]
    return (z[i,p]-z[i,q])+(z[j,q]-z[j,p])


def shuffled_prior(z,b,y):
    """Exact expected credit over a uniform cyclic relabeling of the bias only."""
    if b.ndim!=1 or len(b)!=z.shape[1]:raise ValueError('stationary candidate bias')
    m=len(b)
    d=np.stack([np.roll(b,i)for i in range(m)])
    np.testing.assert_allclose(d.mean(0),np.full(m,d.mean()),atol=1.e-12)
    a=z[None,:,:]+d[:,None,:]
    win=a>=a.max(axis=2,keepdims=True)-1.e-10
    c=win[:,np.arange(len(z)),y]/win.sum(2)
    pure=d>=d.max(1,keepdims=True)-1.e-10
    direct=(pure[:,y]/pure.sum(1,keepdims=True)).mean(0)
    np.testing.assert_allclose(direct,np.full(len(z),1/m),atol=1.e-12)
    np.testing.assert_allclose(top(z+d.mean(0),y),top(z,y))
    return c.mean(0),direct
