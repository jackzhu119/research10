"""Conditional softmax for grouped alternatives, unit L2 on the SUMMED loss.
Features are calculated before the indicated choice. No response times.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import log_softmax
from scipy.optimize import minimize

def histories(y,c):
    """Age and distinct interim options; all unvisited items have tied ranks."""
    y=np.asarray(y)
    if y.ndim!=1 or not np.isin(y,np.arange(c)).all():raise ValueError
    n=len(y);a=np.arange(n)
    # last use at a one-based position. Zero if unseen
    onehot=np.eye(c,dtype=int)[y]
    prev=np.roll(np.maximum.accumulate(onehot*(a[:,None]+1),axis=0),1,axis=0)
    prev[0]=0
    lag=a[:,None]+1-prev
    rank=(prev[:,None,:]>prev[:,:,None]).sum(-1)
    count=np.cumsum(onehot,axis=0)-onehot
    seen=(prev>0).sum(1)
    return lag,rank,count,seen

def loss(w,x,y):
    z=x@w
    logq=log_softmax(z,axis=1)
    value=.5*(w@w)-logq[np.arange(len(y)),y].sum()
    residual=np.exp(logq);residual[np.arange(len(y)),y]-=1.
    grad=w+residual.ravel()@x.reshape(-1,len(w))
    return value,grad

def fit(x,y):
    x=np.ascontiguousarray(x,dtype=float);y=np.asarray(y,dtype=int)
    n,c,h=x.shape
    if not n or y.shape!=(n,) or not np.all((y>=0)&(y<c)) or not np.isfinite(x).all():raise ValueError
    r=minimize(loss,np.zeros(h),args=(x,y),jac=True,method='L-BFGS-B',
               options=dict(ftol=2e-14,gtol=1e-8,maxiter=800,maxls=60,maxcor=30))
    gap=np.linalg.norm(r.jac)
    # Unit strong convexity: primal excess objective <= norm(gradient)^2/2.
    if not np.isfinite(gap) or gap**2/2>1e-7*n:raise ArithmeticError((r.message,n,h,gap))
    return r.x,gap**2/2/n

def logp(x,w):
    return log_softmax(x@w,axis=-1)

def combine(d,keys):
    return np.concatenate([d[g]for g in keys],axis=-1)

def tie_score(z,y,tol=1e-12):
    mask=z>=z.max(axis=-1,keepdims=True)-tol
    return np.take_along_axis(mask,np.asarray(y)[...,None],axis=-1)[...,0]/mask.sum(-1)
