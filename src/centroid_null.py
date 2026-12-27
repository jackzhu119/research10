"""Closed-form AUC null for a nearest-centroid EEG decoder, no order input.

Generate each spatial axis by applying the same fixed temporal feature to
independent standard-normal raw samples. Baseline subtraction and window
overlap are linear, so the scalar observation vector has Gram covariance G.
For centered sensors, retain the d independent axes after orthogonal spatial
projection. This result assumes isotropic Gaussian features on those axes
and exogenous train/test membership and roles, not measured EEG normality.
"""
import numpy as np
from scipy.special import betainc


def kernel(edges,baseline):
    """Equal bin weights before/after time zero. Edges are integer samples."""
    t=np.asarray(edges)
    if t.ndim!=1 or t.dtype.kind not in 'iu' or not t[0]<0<t[-1]or 0 not in t or not np.all(np.diff(t)>0):
        raise ValueError('ordered bin boundaries including zero')
    n=np.searchsorted(t,0)
    mass=np.r_[np.full(n,-float(baseline)/n),np.full(len(t)-1-n,1/(len(t)-1-n))]
    return np.repeat(mass/np.diff(t),np.diff(t))


def gram(t,k):
    """Finite kernel autocorrelation, with disjoint support beyond the epoch."""
    t=np.asarray(t);k=np.asarray(k,dtype=float)
    if t.ndim!=1 or t.dtype.kind not in 'iu'or np.any(t[1:]<=t[:-1])or k.ndim!=1 or not np.isfinite(k).all()or not np.any(k):
        raise ValueError('distinct times and nonzero kernel')
    d=np.abs(np.subtract.outer(t.astype(np.int64),t.astype(np.int64)))
    ac=np.r_[np.correlate(k,k,'full')[len(k)-1:],0.]
    return ac[np.minimum(d,len(k))]


def exact_credit(correlation,dimension):
    """P(A'B>0) for d independent zero-mean Gaussian pairs with common rho.

    Standardize A,B first (positive factors preserve the sign). Squared
    lengths of their sum and difference are 2(1+rho)X and 2(1-rho)Y for
    independent chi-square_d variates. Thus X/(X+Y)>(1-rho)/2. Equality
    in the underlying contest has zero probability for positive variance.
    """
    r=np.asarray(correlation,dtype=float)
    if not isinstance(dimension,(int,np.integer))or dimension<1 or not np.isfinite(r).all()or np.any(np.abs(r)>1+1.e-12):
        raise ValueError('invalid rank or correlation')
    return betainc(dimension*.5,dimension*.5,.5+.5*np.clip(r,-1.,1.))


def weights(roles,train):
    """Create the conventional class-centroid contrast for one training set."""
    y=np.asarray(roles);b=np.asarray(train)
    if y.dtype!=bool or b.dtype!=bool or y.shape!=b.shape or not y[b].any()or y[b].all():raise ValueError('binary training')
    w=np.zeros(b.shape)
    v=y[b]
    w[b]=np.where(v,1./v.sum(),-1./(~v).sum())
    return w


def chance(G,W,i,j,d):
    """G within one command, W training weights for independent commands.

    Inputs i and j refer to positive and negative test observations in the
    flattened array, compared within command. No actual EEG supplied.
    """
    w=np.asarray(W,float)
    G=np.asarray(G,float)
    n=len(G)
    i=np.asarray(i);j=np.asarray(j)
    if G.shape!=(n,n)or w.ndim!=2 or w.shape[1]!=n or i.shape!=j.shape or np.any(i//n!=j//n):
        raise ValueError('independent commands with aligned shared covariance')
    if i.dtype.kind not in 'iu'or j.dtype.kind not in 'iu'or np.any(i<0)or np.any(j<0)or np.any(i>=w.size)or np.any(j>=w.size):
        raise ValueError('invalid held indices')
    if np.any(w.ravel()[i]!=0)or np.any(w.ravel()[j]!=0):raise ValueError('test roles in training')
    h=w@G
    a=(h*w).sum()
    offset=(i%n,j%n)
    b=G.diagonal()[i%n]+G.diagonal()[j%n]-2*G[offset]
    if a<=0 or np.any(b<=0):raise ValueError('degenerate classifier')
    rho=(h.ravel()[i]-h.ravel()[j])/np.sqrt(a*b)
    return exact_credit(rho,d)
