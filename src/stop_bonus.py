"""Out-of-study estimates of a single signed mask bonus.

A probe for end-of-command access. Applying it to any earlier forecast
using a realized future end is deliberately invalid as an online prediction.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit,logit


def bonus(size_fraction,inside,weights):
    """Inclusion log-odds offset for the number of displayed choices."""
    f,y,w=[np.asarray(a,float)for a in (size_fraction,inside,weights)]
    if (f.ndim!=1 or not len(f)or f.shape!=y.shape or f.shape!=w.shape or
         not all(np.isfinite(a).all()for a in (f,y,w)) or (w<=0).any() or
         not np.isfinite(w.sum())or f.min()<=0 or f.max()>=1 or set(y)!={0,1}):
        raise ValueError("Nondegenerate held-source binary outcomes, exposures and positive weights required")
    offset=logit(f)
    z=w/w.sum()
    def score(x):return z@(expit(offset+x)-y)
    # Outward bracketing depends only on finite predictors.
    B=1.+float(abs(offset).max())
    while score(-B)>=0 or score(B)<=0:
        B*=2
        if B>4096:raise ValueError("Insufficient floating point support")
    return brentq(score,-B,B,xtol=1.e-14)


def attach(evidence,mask,coefficient):
    """Optimistic end-available comparator. Output has same shape as input."""
    x=np.asarray(evidence)
    m=np.asarray(mask)
    if (x.shape!=m.shape or x.ndim!=2 or not x.size or x.shape[1]<2 or
           x.dtype.kind not in 'ifu' or not np.isfinite(x).all()or not np.isin(m,[0,1]).all()
           or not m.any(1).all()or not np.isscalar(coefficient)or not np.isfinite(coefficient)):
        raise ValueError("One candidate vector and one binary mask per action required")
    return x+coefficient*m
