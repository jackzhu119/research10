"""Frozen Research10 readout and an observed-marginal preserving completion.

The matrix routines only see sensor-contrast covariances. For a known missing
site, P is a row-orthonormal restriction from full to observed contrasts. Let
T=P R P' and k=dim(T). For measured A, tau=tr(T^-1 A)/k. Among all zero-mean
Gaussian lifts with P S P'=A, minimize KL(N(0,S)||N(0,tau R)). The KL chain
rule fixes the observed term. Choosing exactly the conditional law of the
scaled reference sets the remaining conditional term to zero. This is unique
for nonsingular R,A. Optimizing the remaining marginal term over tau>0 also
gives the stated tau. No Gaussian assumption is imposed on the signals to
apply this second-moment rule. Optimality concerns this divergence only.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.linalg import helmert

FULL='FC3 FC1 FC2 FC4 C3 C1 CZ C2 C4 CP3 CP1 CPZ CP2 CP4'.split()
MOTOR='FC1 FC2 C3 CZ C4 CP1 CP2'.split()


def normalize(x):
    tr=x.trace(axis1=-2,axis2=-1)
    if not (np.isfinite(tr).all() and (tr>0).all()):raise ValueError('Undefined reference power')
    return x/tr[...,None,None]


def subset(source,target):
    if len(set(source))!=len(source) or len(set(target))!=len(target) or len(target)<2:
        raise ValueError('Distinct physical leads needed')
    return helmert(len(target))@np.eye(len(source))[[source.index(k)for k in target]]@helmert(len(source)).T


def measured(x,P):
    return normalize(P@x@P.T)


def power(x,fun,clip=True):
    e,b=np.linalg.eigh((x+x.swapaxes(-1,-2))*.5)
    if clip:e=np.maximum(e,np.maximum(1.e-12,e.mean(axis=-1,keepdims=True)*1e-7))
    return (b*fun(e)[...,None,:])@b.swapaxes(-1,-2)


def invroot(x):
    return power(x,lambda a:a**-.5)


def center(x,weights):
    """Legacy R9 affine-invariant center with the same backtracking."""
    g=np.average(x,axis=0,weights=weights)
    def grad(w):
        i=invroot(w)
        return np.average(power(i@x@i,np.log),axis=0,weights=weights)
    step=1.
    for _ in range(70):
        h=grad(g)
        val=np.linalg.norm(h)
        if val<2e-8:return g
        s=power(g,np.sqrt)
        while step>=1.e-7:
            z=s@power(step*h,np.exp,False)@s
            if np.linalg.norm(grad(z))<val:
                g=z; step=min(1.,1.4*step)
                break
            step*=.5
        else:
            if val<1.e-6:return g
            raise RuntimeError('Source centering stalled')
    raise RuntimeError('Source centering failed')


def weights(y,person):
    w=np.zeros(len(y))
    for label in np.unique(y):
        ids=np.unique(person[y==label])
        for i in ids:
            s=(y==label)&(person==i)
            w[s]=1/(len(ids)*s.sum())
    return w/w.sum()


def shrink(x):
    d=x.shape[-1]
    return .9*x+.1*np.eye(d)/d


def score(x,inv,scale):
    """Head (2,d,d) or (fold,2,d,d). Output (...,) or (fold,n)."""
    x=shrink(x)
    if x.ndim!=3:raise ValueError('Batch of matrices needed')
    a=inv[...,None,:,:]
    val=np.linalg.eigvalsh(a@x@a)
    d=np.square(np.log(np.maximum(val,1.e-12))).sum(-1)
    return (d[...,0,:]-d[...,1,:])/np.asarray(scale)[...,None]


def fit(x,y,person):
    u=shrink(x)
    inv=[]
    for label in (0,1):
        b=y==label
        inv.append(invroot(center(u[b],weights(y[b],person[b]))))
    inv=np.array(inv)
    scale=max(1e-8,np.sqrt(weights(y,person)@score(x,inv,1.)**2))
    return inv,float(scale)


def template(inv):
    r=np.linalg.inv(inv)
    return r@r


def projected_head(inv,P):
    g=template(inv)
    z=measured(g,P)
    return invroot(z*g.trace(axis1=-1,axis2=-2)[...,None,None])


@dataclass
class Conditional:
    P:np.ndarray
    B:np.ndarray
    D:np.ndarray
    precision:np.ndarray

    @classmethod
    def from_reference(cls,P,R):
        np.testing.assert_allclose(P@P.T,np.eye(len(P)),atol=1e-10,rtol=0.)
        R=(R+R.T)*.5
        if np.linalg.matrix_rank(R)<len(R) or np.linalg.eigvalsh(R)[0]<=0:
            raise ValueError('Singular pre-failure reference')
        T=P@R@P.T
        W=np.linalg.inv(T)
        B=R@P.T@W
        D=R-B@P@R
        return cls(P,B,(D+D.T)*.5,W)

    def lift(self,A,residual=True):
        """A is only k by k. No access to a target from the missing sensor."""
        if A.shape[-2:]!=self.precision.shape:raise ValueError('Expected observed contrasts only')
        z=self.B@A@self.B.T
        if residual:
            tau=np.einsum('ij,...ji->...',self.precision,A)/len(self.P)
            z=z+tau[...,None,None]*self.D
        return z


@lru_cache(None)
def spline(missing):
    """Perrin et al. 1989, MNE standard_1020 locations and regularization."""
    from mne.channels import make_standard_montage
    from mne.channels.interpolation import _make_interpolation_matrix
    table=make_standard_montage('standard_1020').get_positions()['ch_pos']
    positions={k.upper():v for k,v in table.items()}
    pos=np.stack([positions[n]for n in MOTOR])
    mask=np.arange(7)!=missing
    w=_make_interpolation_matrix(pos[mask],pos[~mask],alpha=1.e-5)[0]
    np.testing.assert_allclose(w.sum(),1.,atol=1.e-7,rtol=0.)
    return w/w.sum()


def interpolate(missing,method):
    keep=np.arange(7)!=missing
    J=np.zeros((7,6))
    J[keep]=np.eye(6)
    if method=='spline':J[missing]=spline(missing)
    elif method=='average':J[missing]=1./6.
    else:raise ValueError(method)
    return helmert(7)@J@helmert(6).T


def shift(s):
    """One offset per fold. Input includes only available calibration opportunities."""
    if s.ndim!=2 or s.shape[1]>20:raise ValueError('Prefix of at most twenty')
    return s.sum(1)/(32+s.shape[1])
