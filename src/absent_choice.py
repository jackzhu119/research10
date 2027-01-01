"""Symmetric choice calibration with an explicit no-selection option.

Inputs are candidate evidence, never an answer-dependent variable. Rows are
commands, columns are exchangeable alternatives, and the last axis contains
features. The extra alternative ("absent") has a fixed logit of zero.
"""
import numpy as np
from scipy.special import logsumexp


def features(x):
    x=np.asarray(x)
    if (x.ndim!=3 or not x.size or x.shape[1]<2 or x.dtype.kind not in 'iuf'
        or not np.isfinite(x).all()):raise ValueError('Expected complete numeric alternatives')
    return np.concatenate([np.ones((*x.shape[:2],1)),x.astype(float)],axis=-1)


def log_distribution(w,x):
    z=features(x)
    b=np.asarray(w,dtype=float)
    if b.shape!=(z.shape[-1],)or not np.isfinite(b).all():raise ValueError('Wrong coefficients')
    score=z@b
    a=np.column_stack([score,np.zeros(len(score))])
    return a-logsumexp(a,axis=1,keepdims=True)


def fit(x,truth):
    z=features(x);y=np.asarray(truth)
    if (y.shape!=z.shape[:2]or not np.isin(y,[0,1]).all()or
        set(y.sum(1))!={0,1}):raise ValueError('Include both absent and single-target decisions')
    z1=np.concatenate([z,np.zeros((len(z),1,z.shape[-1]))],axis=1)
    label=np.column_stack([y,1-y.sum(1)]).astype(float)
    def residual(w):
        raw=z1@w
        p=raw-logsumexp(raw,axis=1,keepdims=True)
        penalty=w.copy();penalty[0]=0
        r=np.exp(p)
        val=-(label*p).sum()+.5*(penalty@penalty)
        grad=np.einsum('mn,mnk->k',r-label,z1)+penalty
        return val,grad,r
    def hessian(w):
        p=residual(w)[2]
        mu=np.einsum('mn,mnk->mk',p,z1)
        a=z1-mu[:,None,:]
        return np.einsum('mn,mni,mnj->ij',p,a,a)+np.diag(np.r_[0.,np.ones(len(w)-1)])
    w=np.zeros(z.shape[-1])
    # Newton direction with a strictly convex objective; line search avoids
    # relying on a particular BLAS implementation of a generic optimizer.
    for _ in range(80):
        val,g,_=residual(w)
        if abs(g).max()<1.e-7:break
        p=np.linalg.solve(hessian(w),g)
        for k in range(49):
            v=w-p*(.5**k)
            if residual(v)[0]<=val-1.e-4*(.5**k)*(g@p)+1.e-11:break
        else:raise ArithmeticError('Line search failed')
        w=v
    val,g,_=residual(w)
    if not np.isfinite(w).all()or np.max(abs(g))>1.e-6:
        raise ArithmeticError('No converged calibration')
    d=np.exp(log_distribution(w,x))[:,:-1]-y
    check=z.reshape(-1,z.shape[-1]).T@d.ravel()+np.r_[0.,w[1:]]
    np.testing.assert_allclose(check,g,atol=1.e-8,rtol=0)
    return w
