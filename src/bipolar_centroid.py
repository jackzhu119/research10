"""S611. Exact restriction of a centered log-variance nearest-centroid rule.

Training and operation use the same retained examples and electrode-independent
weights. Restricting this classifier equals refitting *this classifier*.
Other models, a changing set of observations and unknown failures are outside
the identity. The model does not recover missing voltages or previous actions.

The supplied five-fold weights derive from Forenzo & He (2023), Figshare,
doi:10.1184/R1/23677098.v1, CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/. Adaptations consist of weighted
centroids of log variances of voltage differences. Research replay only.
"""
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.linalg import helmert


def labels(names):
    if isinstance(names,(str,bytes)):raise ValueError('Supply a list of channel names')
    labels=tuple(str(i).upper().strip() for i in names)
    if len(labels)<3 or len(set(labels))!=len(labels) or '' in labels:
        raise ValueError('At least three distinct physical channels required')
    return labels


def center(x):
    return x-x.mean(-1,keepdims=True)


def feature(v):
    """Natural log pair energies modulo a common multiplicative gain."""
    if not np.isfinite(v).all() or np.any(v<=0):
        raise ValueError('A retained pair has nonpositive or undefined variance')
    return center(np.log(v))


def signals(x):
    """Already band-limited windows x physical sensors x samples."""
    a=np.asarray(x)
    if a.ndim!=3 or min(a.shape)<1 or a.shape[1]<3 or a.shape[2]<2 or np.iscomplexobj(a):
        raise ValueError('Real voltage windows required')
    a=a.astype(float,copy=False)
    i,j=np.triu_indices(a.shape[1],1)
    return feature(np.var(a[:,i]-a[:,j],axis=-1))


def covariances(x):
    """Input is a batch of covariance matrices in SciPy Helmert coordinates."""
    a=np.asarray(x)
    if a.ndim!=3 or min(a.shape)<1 or a.shape[1]!=a.shape[2] or a.shape[1]<2 or np.iscomplexobj(a):
        raise ValueError('Real symmetric contrast covariances required')
    if not np.isfinite(a).all()or not np.allclose(a,a.swapaxes(1,2),atol=1e-11,rtol=1e-10):
        raise ValueError('Nonfinite or asymmetric covariance')
    n=a.shape[1]+1
    h=helmert(n).T
    i,j=np.triu_indices(n,1)
    b=h[i]-h[j]
    return feature(np.sum((b@a)*b,axis=-1))


def invert(x,n):
    """Recover trace-normalized centered sensor covariance for a valid feature.

    Double centering reverses squared distances. A centroid in the classifier
    is a feature vector and need not itself have a physical inverse.
    """
    a=np.asarray(x)
    if n<3 or a.ndim!=2 or a.shape[1]!=n*(n-1)//2 or np.iscomplexobj(a) or not np.isfinite(a).all():
        raise ValueError('Incorrect features')
    dy=np.exp(a-a.max(-1,keepdims=True))
    u=np.zeros((len(a),n,n));i,j=np.triu_indices(n,1)
    u[:,i,j]=u[:,j,i]=dy
    p=np.eye(n)-np.ones((n,n))/n
    c=-.5*p@u@p
    c=c/c.trace(axis1=-2,axis2=-1)[:,None,None]
    if np.any(np.linalg.eigvalsh(c)<-1.e-9):raise ValueError('Not a squared distance matrix')
    return c


def train(z,y,person):
    """Class-wise equal subject weights, then equal trials within person."""
    x=np.asarray(z);y=np.asarray(y);person=np.asarray(person)
    if (x.ndim!=2 or y.shape!=person.shape or y.shape!=(len(x),) or set(y.tolist())!={0,1}
            or np.iscomplexobj(x) or not np.isfinite(x).all()):
        raise ValueError('Expected two classes and one subject per example')
    out=[]
    for k in [0,1]:
        b=y==k
        m=np.mean([x[b&(person==t)].mean(0) for t in np.unique(person[b])],axis=0)
        out.append(center(m))
    return np.stack(out)


def edges(a,b):
    old={frozenset(pair):i for i,pair in enumerate(combinations(labels(a),2))}
    if not set(labels(b))<=set(labels(a)):raise ValueError('Unseen electrode')
    return [old[frozenset(pair)]for pair in combinations(labels(b),2)]


def restrict(z,a,b):
    """For retained edges E and centering H, H_E P_E H = H_E P_E."""
    return center(np.asarray(z)[...,edges(a,b)])


class Centroids:
    def __init__(self,channels,prototypes):
        self.channels=labels(channels)
        g=np.asarray(prototypes)
        n=len(self.channels)
        if g.ndim!=3 or len(g)<1 or g.shape[1:]!=(2,n*(n-1)//2) or np.iscomplexobj(g) or not np.isfinite(g).all():
            raise ValueError('One two-class prototype pair per fold required')
        self.prototypes=center(g.astype(float))
        self.prototypes.setflags(write=False)

    def retain(self,names):
        names=labels(names)
        return Centroids(names,restrict(self.prototypes,self.channels,names))

    def raw(self,z):
        a=np.asarray(z)
        g=self.prototypes
        if (a.ndim!=2 or len(a)==0 or a.shape[1]!=g.shape[2] or np.iscomplexobj(a)
                or not np.isfinite(a).all()):raise ValueError('Incorrect features')
        return (2*(g[:,1]-g[:,0])@center(a).T +
                ((g[:,0]-g[:,1])*(g[:,0]+g[:,1])).sum(1)[:,None])/a.shape[1]

    def margin(self,z,quiet=None):
        """First 20 quiet features, if provided, must use the same surviving sites."""
        scores=self.raw(z)
        if quiet is not None:
            if len(quiet)!=20:raise ValueError('Twenty independent quiet windows required')
            scores=scores-self.raw(quiet).sum(1,keepdims=True)/52.
        return scores.mean(0)

    def predict(self,windows,names,quiet=None):
        model=self.retain(names)
        if windows.shape[1]!=len(model.channels):raise ValueError('Physical input mismatch')
        return model.margin(signals(windows),None if quiet is None else signals(quiet))

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez_compressed(f,names=self.channels,centers=self.prototypes)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False)as z:return cls(z['names'],z['centers'])
