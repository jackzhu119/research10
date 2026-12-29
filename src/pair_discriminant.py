"""A sufficient-statistic motor decoder for known sensor loss (S628).

With a fixed set of examples, their subject weights and the feature map
from bipolar_centroid, any reordering/restriction to remaining sites is
linear in feature space. Let E select surviving pairs, and H have
orthonormal rows perpendicular to a common offset on those pairs. Then
H E (I-11'/d) = H E. Means and within-class scatter transform by H E.
Compute shrinkage *after* this restriction. Restricting a pre-inverted
covariance or an already-fitted classifier would not have this property.

This model stores no raw training windows. It needs a supplied list of
surviving sites; it neither detects nor repairs a missing waveform.
Research replay only. The optional reference weights use Forenzo & He
2023, doi:10.1184/R1/23677098.v1 (CC BY 4.0), transformed to moments.
"""
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.linalg import helmert
from bipolar_centroid import labels,edges,center,signals


def _real(v):
    x=np.asarray(v)
    if x.dtype.kind not in 'fiu' or not np.isfinite(x).all():raise ValueError('finite real values required')
    return x.astype(float,copy=False)


def sufficient(z,hand,participant):
    x=center(_real(z))
    y=np.asarray(hand);g=np.asarray(participant)
    if x.ndim!=2 or y.shape!=g.shape or y.shape!=(len(x),)or set(y.tolist())!={0,1}:
        raise ValueError('one label and person ID per observation, both classes')
    if g.dtype.kind not in 'uiUS' or any(str(q)==''for q in g):
        raise ValueError('valid person identifiers required')
    weights=np.zeros(len(y));means=[]
    for k in (0,1):
        ix=y==k
        people,idx,c=np.unique(g[ix],return_inverse=True,return_counts=True)
        weights[ix]=.5/len(people)/c[idx.ravel()]
        means.append(2*(weights[ix]@x[ix]))
    mu=np.stack(means)
    v=x-mu[y.astype(int)]
    cov=v.T@(weights[:,None]*v)
    return mu,(cov+cov.T)/2,1./(weights@weights)


def _coefficients(mu,S,count):
    d=S.shape[-1]
    t=np.trace(S,axis1=-2,axis2=-1)/d
    if np.any(t<=0):raise ValueError('no within-class variance')
    a=(S*S).mean((-2,-1))
    den=(count+1)*(a-t*t/d)
    h=np.minimum(1.,np.divide(a+t*t,den,out=np.ones_like(den),where=den>0))
    regularized=S*(1.-h[:,None,None])+np.eye(d)*(t*h)[:,None,None]
    v=np.linalg.solve(regularized,(mu[:,1]-mu[:,0])[...,None])[...,0]
    return v,-(mu.mean(1)*v).sum(1),h


@dataclass(frozen=True)
class Discriminant:
    names:tuple
    weight:np.ndarray
    offset:np.ndarray
    shrinkage:np.ndarray

    def raw(self,z):
        x=_real(z)
        if x.ndim!=2 or not len(x)or x.shape[1]!=self.weight.shape[1]:
            raise ValueError('one feature per surviving pair')
        return self.weight@center(x).T+self.offset[:,None]

    def margin(self,z,quiet=None):
        values=self.raw(z)
        if quiet is not None:
            if len(quiet)!=20:raise ValueError('twenty reference windows required')
            values-=self.raw(quiet).sum(1,keepdims=True)/52.
        return values.mean(0)

    def predict(self,windows,quiet=None):
        if np.ndim(windows)!=3 or windows.shape[1]!=len(self.names):
            raise ValueError('physical channel count mismatch')
        return self.margin(signals(windows),None if quiet is None else signals(quiet))


class Moments:
    def __init__(self,names,means,cov,count):
        self.names=labels(names)
        d=len(names)*(len(names)-1)//2
        self.means=_real(means).copy()
        self.cov=_real(cov).copy()
        self.count=_real(count).copy()
        n=self.count.size
        if (not n or self.count.shape!=(n,) or np.any(self.count<2) or
                self.means.shape!=(n,2,d) or self.cov.shape!=(n,d,d) or
                not np.allclose(self.cov,self.cov.swapaxes(-1,-2),rtol=1.e-10,atol=1.e-13)):
            raise ValueError('invalid moment shapes or asymmetry')
        if np.any(np.linalg.eigvalsh(self.cov)< -1.e-9):
            raise ValueError('invalid scatter')
        for x in (self.means,self.cov,self.count):x.setflags(write=False)

    @classmethod
    def fit(cls,names,z,y,g,folds):
        pieces=[sufficient(z[ix],y[ix],g[ix])for ix in folds]
        return cls(names,*[np.stack(t)for t in zip(*pieces)])

    def retain(self,names):
        seq=labels(names)
        ix=edges(self.names,seq)
        H=helmert(len(ix))
        U=self.means[:,:,ix]@H.T
        S=H@self.cov[:,ix,:][:,:,ix]@H.T
        w,b,rho=_coefficients(U,S,self.count)
        return Discriminant(seq,w@H,b,rho)

    def predict(self,windows,names,quiet=None):
        return self.retain(names).predict(windows,quiet)

    def save(self,path):
        d=self.cov.shape[-1];i,j=np.triu_indices(d)
        with Path(path).open('xb')as f:
            np.savez_compressed(f,names=self.names,means=self.means,triangle=self.cov[:,i,j],count=self.count)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False)as u:
            names=u['names'];d=len(names)*(len(names)-1)//2
            i,j=np.triu_indices(d)
            a=np.zeros((len(u['count']),d,d))
            if u['triangle'].shape!=(len(a),len(i)):raise ValueError('invalid triangle')
            a[:,i,j]=a[:,j,i]=u['triangle']
            return cls(names,u['means'],a,u['count'])
