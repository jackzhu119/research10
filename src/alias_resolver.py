"""S599. Redistribute equal-mask ties without modifying other winners.

Input option IDs use row-major order. 'direct' is one uncorrected flash
score per position in a complete, equal-exposure prefix. 'aux' is a vector
of earlier, fully available, training-rank-corrected flash scores from
the SAME command, in the same slot convention. No true label is required.
Keep actual delays and layout for verification. This cannot identify a
winner if the requested option was outside the original winning set.
"""
import numpy as np


def matrix(h=6):
    if not isinstance(h,(int,np.integer))or h<2:raise ValueError('board width')
    y,x=np.divmod(np.arange(h*h),h)
    return ((abs(x[:,None]-x)+abs(y[:,None]-y))==1).astype(float)


def _finite(a,shape):
    x=np.asarray(a)
    if x.shape!=shape or x.dtype.kind not in 'buif' or not np.isfinite(x).all():
        raise ValueError('shape or nonfinite entry')
    return x.astype(float)


def _layout(a,h):
    if np.ndim(a)!=2 or not len(a):raise ValueError('need an incidence matrix')
    v=_finite(a,(len(a),h*h))
    if not np.isin(v,[0,1]).all():raise ValueError('expected binary incidence')
    return v


def fingerprints(a,valid,h=6):
    """One centered vector per possible target. Zero at own locations."""
    board=matrix(h)
    a=_layout(a,h)
    v=_finite(valid,(len(a),))
    if not np.isin(v,[0,1]).all():raise ValueError('binary availability')
    free=(1-a)*v[:,None]
    n=free.sum(0)
    count=a@board
    center=(count*free).sum(0)/np.maximum(n,1.)
    return free*(count-center)


def credits(votes,aux,layout):
    """Within the winning set, retain the mass of every distinct signature."""
    v=np.asarray(layout)
    if v.ndim!=2 or not min(v.shape) or not np.isin(v,[0,1]).all():raise ValueError('layout')
    n=v.shape[1]
    u=_finite(votes,(n,))
    z=_finite(aux,(n,))
    winners=np.flatnonzero(u>=u.max()-1.e-10)
    out=np.zeros_like(u)
    for signature in np.unique(v[:,winners].T,axis=0):
        group=winners[(v[:,winners]==signature[:,None]).all(0)]
        best=group[z[group]>=z[group].max()-1.e-10]
        out[best]=len(group)/(len(winners)*len(best))
    return out


def resolve(layout,direct,aux,h=6):
    a=_layout(layout,h)
    exposure=a.sum(0)
    if np.ptp(exposure)or exposure.min()==0:raise ValueError('positive balanced exposures')
    s=_finite(direct,(len(a),))
    if np.ndim(aux)!=1 or len(aux)>len(a):raise ValueError('aligned prefix')
    q=_finite(aux,(len(aux),))
    f=fingerprints(a,np.arange(len(a))<len(q),h)[:len(q)]
    return credits(s@a,q@f,a)
