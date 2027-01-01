"""Decoders on dry-electrode cVEP epochs (Spüler, 2017).

One score becomes available per completed epoch. Only the supplied
calibration labels determine phase sign and the spatial projection.
"""
import numpy as np
from scipy.linalg import eigh

N=630
KEYS=32
SHIFT=20


def bands(x):
    a=np.asarray(x)
    if (a.ndim!=3 or not a.size or a.shape[2]!=N or
        a.dtype.kind not in 'iuf' or not np.isfinite(a).all()):
        raise ValueError('Expected channels by 630 samples in each epoch')
    v=np.fft.rfft(a.astype(float),axis=2)
    f=np.fft.rfftfreq(N,1/600.)
    v[:,:,(f<1)|(f>30)]=0
    return np.fft.irfft(v,n=N,axis=2)


def fit(x,targets):
    """Rotation-pooled evoked mean and one regularized canonical variate."""
    a=bands(x)
    y=np.asarray(targets)
    if (y.dtype.kind not in 'iu' or y.shape!=(len(a),)or
        not np.array_equal(np.unique(y),np.arange(KEYS))):
        raise ValueError('Require 32 calibration options, with labels from 0 to 31')
    samples=np.arange(N)
    templates=[]
    for sign in [1,-1]:
        t=(samples[None,:]+sign*SHIFT*y.astype(int)[:,None])%N
        templates.append(np.take_along_axis(a,t[:,None,:],axis=2).mean(axis=0))
    power=np.array([(t*t).sum()for t in templates])
    if power.max()<=0:raise ValueError('No evoked calibration signal')
    idx=int(power.argmax())
    sign=[1,-1][idx]
    m=templates[idx]
    n=len(a)*N
    cov=np.einsum('ijk,ilk->jl',a,a)/n
    r=cov.shape[0]
    mu=np.trace(cov)/r
    beta=np.mean(cov**2)
    den=(n+1)*(beta-mu**2/r)
    lam=min((beta+mu**2)/den,1.)if den>0 else 1.
    stabilizer=(1.-lam)*cov+lam*mu*np.eye(r)
    _,vec=eigh(m@m.T/N,stabilizer)
    spatial=vec[:,-1]
    ix=(samples[None,:]-sign*SHIFT*np.arange(KEYS)[:,None])%N
    shifted=m[:,ix].transpose(1,0,2)
    return shifted,spatial,sign,power


def normalize(x):
    dz=np.linalg.norm(x,axis=1)
    return x/np.where(dz==0.,1.,dz)[:,None]


def scores(x,group,model):
    a=bands(x)
    template,w,sign,power=model
    ids=np.asarray(group)
    if (ids.dtype.kind not in 'iu' or ids.shape!=(len(a),)or
        not np.all(np.diff(ids.astype(int))>=0)or
        a.shape[1:]!=template.shape[1:]):
        raise ValueError("Supply ordered test groups and calibration-matched channels")
    boundary=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1,len(ids)]
    for i,j in zip(boundary,boundary[1:]):a[i:j]=a[i:j].cumsum(0)
    def project(m):return normalize(np.einsum('ijk,j->ik',m,w))
    def concat(m):return normalize(m.reshape(len(m),-1))
    return np.stack([h(a)@h(template).T for h in [project,concat]])
