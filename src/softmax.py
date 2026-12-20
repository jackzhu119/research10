"""Standardization and fixed-penalty multiclass logistic regression."""
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

class Logistic:
    def __init__(self, reg=.001):
        self.reg=reg
    def fit(self,X,y,weights=None):
        self.classes=np.unique(y)
        n=len(y)
        assert X.shape[0]==n and np.isfinite(X).all()
        w=np.ones(n) if weights is None else np.asarray(weights,float)
        assert len(w)==n and (w>=0).all() and w.sum()>0
        w=w/w.sum()
        self.mean=w@X
        self.scale=np.sqrt(w@((X-self.mean)**2))
        self.scale[self.scale==0]=1
        A=self.transform(X)
        T=(y[:,None]==self.classes).astype(float)
        assert np.all(w@T>0)
        k=T.shape[1]
        def fun(b):
            B=b.reshape(A.shape[1],k)
            z=A@B
            log=z-logsumexp(z,axis=1,keepdims=True)
            f=-w@(T*log).sum(1)+self.reg*.5*np.sum(B[1:]**2)
            g=A.T@(w[:,None]*(np.exp(log)-T))
            g[1:]+=self.reg*B[1:]
            return f,g.ravel()
        opt=minimize(fun,np.zeros(A.shape[1]*k),method='L-BFGS-B',jac=True,
                     options=dict(gtol=1e-9,ftol=1e-13,maxiter=1000))
        self.maxgrad=np.max(abs(opt.jac))
        if not opt.success or self.maxgrad>1e-5:raise ArithmeticError((opt.message,self.maxgrad))
        self.B=opt.x.reshape(A.shape[1],k)
        return self
    def transform(self,X):
        return np.column_stack([np.ones(len(X)),(X-self.mean)/self.scale])
    def logprob(self,X):
        z=self.transform(X)@self.B
        return z-logsumexp(z,axis=1,keepdims=True)

def metrics(logp,y):
    assert logp.shape[0]==len(y) and np.issubdtype(y.dtype,np.integer)
    assert y.min()>=0 and y.max()<logp.shape[1] and np.isfinite(logp).all()
    p=np.exp(logp)
    np.testing.assert_allclose(p.sum(1),1,atol=1e-10)
    row=np.arange(len(y))
    return dict(loss=-logp[row,y], accuracy=100*(p.argmax(1)==y),
                brier=np.square(p).sum(1)-2*p[row,y]+1)
