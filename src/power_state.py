"""S665-666. Participant-specific spatial power and tangent controls.

Use only for retrospective research. State is specific to a known failed
electrode. Input is an ordered scalp-voltage contrast covariance, not a
raw voltage. One physically missing electrode means five remaining
contrasts for this montage.

For covariance A of the measured contrasts, the expected second moment
completion is B A B.T + tr(W A) D/d. For each CSP filter w its power equals
tr([B.T w w.T B + (w.T D w) W/d] A). Computing the four traces needs no
missing waveform. Ratios remove any common positive normalization of A.
This propagates power uncertainty, not uncertainty of the logarithm or
the classification decision. A distribution-free identity for this lift,
not an unbiased estimate of a particular missing signal.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from rest_mdm import Conditional,subset,normalize,MOTOR,invroot,power
from personal_quiet import Personal,load_cov

HEADS=('tangent','csp')


def validate(a,d=None,size=None):
    x=np.asarray(a,dtype=float)
    if (x.ndim!=3 or not len(x) or x.shape[-1]!=x.shape[-2] or not x.shape[-1]
            or (d is not None and x.shape[-1]!=d)or (size is not None and len(x)!=size)
            or not np.isfinite(x).all()or np.max(abs(x-x.transpose(0,2,1)))>1.e-8
            or np.min(np.linalg.eigvalsh(x))< -1.e-8 or (x.trace(axis1=1,axis2=2)<=0).any()):
        raise ValueError('Need finite positive scatter matrices of the specified size')
    return x


def powers(c,f):
    return np.einsum('ki,nij,kj->nk',f,c,f)


def features(p):
    p=np.asarray(p,float)
    if p.ndim!=2 or p.shape[1]!=4 or not np.isfinite(p).all()or np.min(p)<=0:
        raise ValueError('Four positive powers required')
    return np.log(p/p.sum(1,keepdims=True))


class CSP:
    """Two filters at each extreme. Only the labeled source session enters fit."""
    def __init__(self,train,y):
        train=normalize(validate(train))
        y=np.asarray(y)
        if (train.shape[2]<4 or y.shape!=(len(train),)or not np.isin(y,[0,1]).all()
                or np.bincount(y.astype(int),minlength=2).min()<2):
            raise ValueError('Need four or more contrasts and examples of both classes')
        l,r=[train[y==j].mean(0)for j in [0,1]]
        if np.linalg.eigvalsh(l+r).min()<=0:raise ValueError('Singular training scatter')
        lam,u=eigh(r,l+r)
        self.f=u[:,[0,1,-2,-1]].T
        np.testing.assert_allclose(self.f@(r+l)@self.f.T,np.eye(4),atol=2.e-9)
        np.testing.assert_allclose(self.f@r@self.f.T,np.diag(lam[[0,1,-2,-1]]),atol=2.e-9)
        z=features(powers(train,self.f))
        est=LinearDiscriminantAnalysis(solver='lsqr',priors=[.5,.5],shrinkage='auto').fit(z,y.astype(int))
        self.coef=est.coef_.ravel().copy()
        self.bias=est.intercept_.item()
        np.testing.assert_allclose(self.score(train),est.decision_function(z),atol=1.e-9)

    def score(self,c):
        v=validate(c,self.f.shape[1])
        return features(powers(v,self.f))@self.coef+self.bias

    def compile(self,quiet,missing,residual=True):
        if type(missing)!=int or not 0<=missing<len(MOTOR)or self.f.shape!=(4,6):
            raise ValueError('Need one known loss and the seven-site head')
        keep=tuple(name for j,name in enumerate(MOTOR)if j!=missing)
        q=normalize(validate(quiet,6,20))
        cond=Conditional.from_reference(subset(MOTOR,keep),q.mean(0))
        a=self.f@cond.B
        matrix=a[:,:,None]*a[:,None,:]
        if residual:
            variance=((self.f@cond.D)*self.f).sum(1)
            matrix+=variance[:,None,None]*cond.precision[None]/len(cond.P)
        return PowerState(keep,(matrix+matrix.transpose(0,2,1))*.5,self.coef.copy(),self.bias)


@dataclass(frozen=True)
class PowerState:
    sites:tuple
    kernels:np.ndarray
    weight:np.ndarray
    bias:float

    def __post_init__(self):
        if (not isinstance(self.sites,tuple) or len(self.sites)!=6 or
                tuple(t for t in MOTOR if t in self.sites)!=self.sites or
                self.kernels.shape!=(4,5,5) or self.weight.shape!=(4,) or
                not np.isfinite(self.weight).all()or not np.isfinite(self.bias)):
            raise ValueError('Invalid five-contrast state')
        validate(self.kernels,5,4)
        self.kernels.setflags(write=False)
        self.weight.setflags(write=False)

    def transform(self,scatter,sites):
        if tuple(sites)!=self.sites:raise ValueError('Measurement order does not match the known loss')
        return np.einsum('kij,nji->nk',self.kernels,validate(scatter,5))

    def score(self,scatter,sites):
        return features(self.transform(scatter,sites))@self.weight+self.bias

    def compact(self):
        # Four symmetric 5 x 5 kernels, four coefficients and one intercept.
        i,j=np.triu_indices(5)
        return np.r_[self.kernels[:,i,j].ravel(),self.weight,self.bias]

    @classmethod
    def unpack(cls,sites,parameters):
        a=np.array(parameters,float,copy=True)
        if a.shape!=(65,):raise ValueError('Need 65 numeric parameters, plus physical sites')
        i,j=np.triu_indices(5)
        k=np.zeros((4,5,5))
        k[:,i,j]=a[:60].reshape(4,15)
        k[:,j,i]=k[:,i,j]
        return cls(tuple(sites),k,a[60:64],float(a[-1]))


class Fitted:
    def __init__(self,train,y,quiet,kind):
        x=normalize(validate(train))
        self.n=x.shape[-1]
        self.kind=kind
        q=normalize(validate(quiet,self.n,20))
        self.q=q
        if kind=='csp':self.head=CSP(x,y)
        elif kind=='tangent':self.head=Personal(x,y,q)
        else:raise ValueError('Unknown head')
        self.anchor=self.score(q)

    def score(self,c):
        x=normalize(validate(c,self.n))
        return self.head.score(x if self.kind=='csp'else load_cov(x))

    def align(self,q,x):
        old=load_cov(self.q,20).mean(0)
        fresh=load_cov(normalize(validate(q,self.n,20)),20).mean(0)
        b=power(old,np.sqrt)@invroot(fresh)
        np.testing.assert_allclose(b@fresh@b.T,old,atol=1.e-10)
        x=normalize(validate(x,self.n))
        return self.head.score(b@(x if self.kind=='csp'else load_cov(x))@b.T)
