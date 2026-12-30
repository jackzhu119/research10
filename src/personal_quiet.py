"""Paired task-free baselines for an individual's trained decoder (research replay)."""
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from rest_mdm import center,invroot,power


def load_cov(c,n=None):
    c=np.asarray(c,dtype=np.float64)
    if c.ndim!=3 or c.shape[1]!=c.shape[2] or not len(c) or (n and len(c)!=n):
        raise ValueError("Need a stack of trace-normalized covariances")
    if not np.isfinite(c).all() or np.max(np.abs(c-c.transpose(0,2,1)))>1e-9:
        raise ValueError("Nonfinite or asymmetric")
    if np.max(np.abs(c.trace(axis1=1,axis2=2)-1))>1e-8 or np.linalg.eigvalsh(c).min()<-1e-8:
        raise ValueError("Invalid covariance")
    d=c.shape[1]
    return .9*c+.1*np.eye(d)/d


def tangent(c,root):
    a=power(root@c@root,np.log)
    j,k=np.triu_indices(len(root))
    return a[:,j,k]*np.where(j==k,1.,np.sqrt(2.))


class Personal:
    """The reference, LDA and quiet pairing are fitted without target trials."""
    def __init__(self,train,y,quiet):
        c=load_cov(train)
        self.previous=load_cov(quiet,20)
        y=np.asarray(y)
        if y.shape!=(len(c),) or set(y)!={0,1} or np.bincount(y.astype(int)).min()<2:
            raise ValueError("Need previous labelled binary trials")
        self.root=invroot(center(c,np.ones(len(c))))
        s=LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto",priors=[.5,.5])
        s.fit(tangent(c,self.root),y.astype(int))
        self.weight=s.coef_.ravel().copy()
        self.bias=s.intercept_.item()
        if not np.array_equal(s.classes_,[0,1]):raise ValueError("Check label coding")
        np.testing.assert_allclose(self.score(c),s.decision_function(tangent(c,self.root)),atol=1.e-10)

    def score(self,loaded):
        v=tangent(loaded,self.root)@self.weight+self.bias
        if not np.isfinite(v).all():raise ValueError("Bad score")
        return v

    def prepare(self,quiet):
        target=load_cov(quiet,20)
        old=self.previous.mean(0)
        new=target.mean(0)
        align=power(old,np.sqrt)@invroot(new)
        np.testing.assert_allclose(align@new@align.T,old,atol=1.e-10,rtol=0)
        before=self.score(self.previous)
        after=self.score(target)
        return dict(align=align,before=before,after=after,
                    absolute=after.sum()/52.,change=(after.sum()-before.sum())/52.)

    def apply(self,x,state):
        c=load_cov(x)
        v=self.score(c)
        a=state['align']
        aligned=self.score(a@c@a.T)
        if len(v)<=20:raise ValueError('Prefix and tail both required')
        return dict(raw=v,absolute=v-state['absolute'],change=v-state['change'],
                    aligned=aligned,delayed=v[20:]-v[:20].mean())


def hand_stats(y,p):
    """Signed recall gap as an integer numerator and denominator."""
    y=np.asarray(y)
    p=np.asarray(p)
    if p.dtype!=bool or y.ndim!=1 or p.shape[-1]!=len(y) or set(y)!={0,1}:
        raise ValueError("Require paired binary decisions with both hands present")
    n,m=[int(np.sum(y==j))for j in (0,1)]
    l=(~p[...,y==0]).sum(-1,dtype=np.int64)
    r=p[...,y==1].sum(-1,dtype=np.int64)
    gap=(r*n-l*m)/(n*m)
    return dict(gap=gap,lower=np.minimum(l/n,r/m),ba=(l/n+r/m)*.5,left=l/n,right=r/m)


def warning(gap,direction):
    a,b=np.broadcast_arrays(np.asarray(gap,float),np.asarray(direction,float))
    if not np.all(np.isfinite(a)) or np.max(np.abs(a))>1 or not np.isin(b,[-1,0,1]).all():
        raise ValueError("Gap in [-1,1], direction in {-1,0,1}")
    return dict(hit=.5+.5*np.sign(a)*b,gain=.5*a*b,regret=.5*(np.abs(a)-a*b))
