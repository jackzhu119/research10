"""S658: pooled OAS shrinkage on centered class residuals with equal priors."""
import numpy as np


def moments(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y)
    if x.ndim!=2 or y.shape!=(len(x),)or set(y)!={0,1} or not np.isfinite(x).all():
        raise ValueError("Require binary support and finite event features")
    n=np.bincount(y.astype(int))
    s=np.stack([x[y==j].sum(0)for j in [0,1]])
    return n,s,x.T@x


def combine(*terms):
    return tuple(np.sum(t,axis=0)for t in zip(*terms))


def head(stats):
    n,s,q=stats
    mean=s/n[:,None]
    d=q.shape[0]
    c=(q-s.T@mean)/n.sum()
    c=(c+c.T)*.5
    mu=np.trace(c)/d
    a=np.mean(c*c)
    b=(n.sum()+1)*(a-mu**2/d)
    if mu<=0:raise ValueError("No residual scatter")
    shrink=min((a+mu**2)/b,1.)if b>0 else 1.
    cov=c*(1-shrink)+mu*shrink*np.eye(d)
    w=np.linalg.solve(cov,mean[1]-mean[0])
    return w,-mean.mean(0)@w


def margin(model,x):
    w,bias=model
    return x@w+bias
