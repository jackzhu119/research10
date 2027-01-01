"""Identical deadlines for comparing candidate-mask sequences at a common cadence."""
import numpy as np
from scipy.special import ndtr


def _binary(a):
    a=np.asarray(a)
    if a.ndim!=2 or len(a)<1 or a.shape[1]<2 or not np.isin(a,[0,1]).all():
        raise ValueError('Need nonempty binary flash by candidate mask')
    return a.astype(bool)


def clock(mask,scores):
    """Exact summation of recorded floating-point scores at every deadline.

    Return the ordinary cumulative sums and a one-flash circular shift inside
    each evaluated prefix. No future score enters either set of sums.
    """
    a=_binary(mask)
    z=np.asarray(scores)
    if z.shape!=(len(a),)or z.dtype.kind not in 'iuf' or not np.isfinite(z).all():
        raise ValueError('A finite score per row is required')
    if z.dtype.kind=='f':
        if z.dtype.itemsize>8:raise ValueError('At most 64-bit float')
        ratios=[float(x).as_integer_ratio()for x in z]
        b=max(k for j,k in ratios)
        x=np.array([j*(b//k)for j,k in ratios],object)
    else:x=np.array([int(v)for v in z],object)
    aligned=np.cumsum(x[:,None]*a,axis=0)
    lag=x[:,None]*a[0]
    lag[1:]+=np.cumsum(x[:-1,None]*a[1:],axis=0)
    return aligned,lag


def expected(mask):
    """Unit Gaussian class separation marker. Not multi-option accuracy.

    For equally likely hypotheses Y=i or j and independent conditional
    N(+/-0.5,1) scores, the log likelihood ratio for the true option over
    the rival is N(D/2,D), where D counts flashes separating that pair.
    All common exposures cancel. Return correct-pair probability for each
    true key, averaging the other options, with half credit at zero.
    """
    a=_binary(mask)
    d=np.cumsum(a[:,:,None]!=a[:,None,:],axis=0)
    return (ndtr(.5*np.sqrt(d)).sum(2)-.5)/(a.shape[1]-1)


def actual(sums,answer):
    """Winner credit and pairwise credit against each rival at every deadline."""
    z=np.asarray(sums)
    if z.ndim!=2 or z.shape[1]<2 or type(answer)!=int or not 0<=answer<z.shape[1]:
        raise ValueError('Need valid index')
    top=z==z.max(1,keepdims=True)
    d=z[:,answer,None]
    return (top[:,answer]/top.sum(1),
            ((z<d).sum(1)+.5*((z==d).sum(1)-1))/(z.shape[1]-1))
