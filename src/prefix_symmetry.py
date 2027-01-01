"""What distinctions can be supported by the displayed binary role code?

A positive residual may be legitimate auxiliary information. The projected
choice is *not* a certified real-time predictor. For example the total mass
placed on a group may itself depend on future records.
"""
import numpy as np


def labels(displayed):
    a=np.asarray(displayed)
    if (a.ndim!=2 or a.shape[1]<2 or a.dtype.kind not in 'biuf'
        or not np.isin(a,[0,1]).all()):raise ValueError('Expect rows of binary stimuli and columns of keys')
    if not len(a):return np.zeros(a.shape[1],int)
    # Keep all bits, with no 32- or 64-stimulus limit.
    _,idx=np.unique(np.packbits(a.astype(np.uint8).T,axis=1),axis=0,return_inverse=True)
    return idx.ravel()


def group(displayed,p):
    ix=labels(displayed);size=np.bincount(ix)
    x=np.asarray(p)
    if (x.ndim<1 or not x.size or x.shape[-1]!=len(ix)or x.dtype.kind not in 'fibu'
         or not np.isfinite(x).all()or x.min()<0 or not np.allclose(x.sum(-1),1.,rtol=0,atol=1.e-11)):
        raise ValueError('A probability distribution over candidates is required')
    v=x.reshape(-1,len(ix)).astype(float)
    # Average each class independently, leaving its mass unchanged.
    z=np.stack([np.bincount(ix,weights=row)/size for row in v])
    y=z[:,ix].reshape(x.shape)
    signed=x-y
    return dict(classes=len(size),index=ix,size=size[ix],projected=y,residual=signed,
       tv=np.abs(signed).sum(-1)*.5,max_single=np.abs(signed).max(-1),
       uniform_code=len(size)/len(ix))


def flow(displayed,base,observed):
    """Two inputs must have the same meaning. Tie distributions recommended."""
    a,b=map(np.asarray,(base,observed))
    if a.shape!=b.shape:raise ValueError('Matching decisions required')
    x=group(displayed,a);y=group(displayed,b)
    one=y['residual']-x['residual']
    mass=y['projected']-x['projected']
    return dict(within=one,between=mass,delta=b-a)
