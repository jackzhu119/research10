"""Discard only overlaps that have no observed within-channel variation.

When both fragments are constant, unrelated constant recordings with
different offsets are compatible. A graph that retains those edges is
useful for conservative split assignment but misleading for reconstruction.
"""
import numpy as np


def varying(x,e):
    """A common sensor must have a nonconstant overlap in BOTH windows."""
    if x.ndim!=3 or x.shape[1]<5 or x.dtype!=np.float32 or not np.isfinite(x).all():
        raise ValueError('expected finite single-precision windows')
    n,width,channels=x.shape
    d=np.diff(x,axis=1)!=0
    suffix=np.logical_or.accumulate(d[:,::-1],axis=1)[:,::-1]
    prefix=np.logical_or.accumulate(d,axis=1)
    yes=np.empty(len(e),bool)
    for k in range(0,len(e),25000):
        i,j,t=e[k:k+25000].T
        if np.any(t<1)or np.any(t>width-4):raise ValueError('invalid lag')
        yes[k:k+len(i)]=(suffix[i,t]&prefix[j,width-t-2]).any(1)
    return e[yes]
