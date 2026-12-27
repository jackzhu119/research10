"""Index observed repetitions without inventing a nominal rotation order."""
import numpy as np


def occurrences(flash):
    """Return source-row IDs indexed by [block, item, occurrence]."""
    z=np.asarray(flash)
    if z.ndim!=3 or z.shape[2]!=8 or z.dtype.kind not in 'iu':
        raise ValueError('expect blocks by runs by eight objects')
    b,k,m=z.shape
    if not k or not b or not np.all(np.sort(z[:,0,:],axis=1)==np.arange(m)):
        raise ValueError('missing first rotation')
    flat=z.reshape(b,k*m)
    idx=flat.argsort(axis=1,kind='stable').reshape(b,m,k)
    rows=idx+np.arange(b)[:,None,None]*k*m
    if not np.all(z.ravel()[rows]==np.arange(m)[None,:,None]):
        raise ValueError('each object needs K measured exposures')
    return rows
