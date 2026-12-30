"""A physical-ID crossover within each repeated ERP command.

This is a diagnostic design, not a proposal to stratify a production test
with knowledge of target identity. Training and test examples are always
disjoint, and the held flashes never change between fits.
"""
from functools import lru_cache
import numpy as np


@lru_cache(None)
def rectangles(R):
    if type(R)!=int or not 8<=R<=10000:raise ValueError('Expect 8 or more repetitions')
    values=[]
    for a in range(R):
        for c in (a-R//2,a+R//2):
            for d in [-2,2]:
                t=(a,c,a+d,c+d)
                if 0<=min(t)and max(t)<R:values.append(t)
    return tuple(values)


def exclude(run,tick,anchors,width):
    """Whether a raw interval intersects a held/guard interval within its run."""
    run=np.asarray(run);tick=np.asarray(tick)
    ix=np.asarray(anchors).ravel()
    if (type(width)!=int or width<1 or width>2**61 or tick.ndim!=1 or tick.dtype.kind not in 'iu'
        or run.shape!=tick.shape or run.dtype.kind not in 'iuU' or not len(ix)
        or ix.dtype.kind not in 'iu'or ix.min()<0 or ix.max()>=len(tick)
        or tick.min()<0 or tick.max()>2**61):
        raise ValueError('Use aligned raw starts, positive integer width, valid anchor indices')
    q=tick.astype(np.int64)
    out=np.zeros(len(q),bool)
    for v in np.unique(run):
        indices=ix[run[ix]==v]
        t=np.sort(q[indices])
        pos=run==v
        out[pos]=np.searchsorted(t,q[pos]+width)>np.searchsorted(t,q[pos]-width,side='right')
    return out


def allocate(r,seed):
    n,k,R=r['n'],r['k'],r['R']
    if (n,k)not in [(12,2),(36,1)]:raise ValueError('Unsupported role counts')
    x=np.asarray(r['code']);y=np.asarray(r['y'])
    if x.ndim!=1 or y.shape!=x.shape or not np.isin(y,[0,1]).all():raise ValueError('Invalid trial inventory')
    cod=x.reshape(-1,R,n)
    if not np.all(np.sort(cod,axis=-1)==np.arange(n)):raise ValueError('Incomplete repeated codes')
    C=len(cod);m=n//2
    ix=np.arange(len(y)).reshape(C,R,n)
    lookup=np.take_along_axis(ix,np.argsort(cod,axis=2),axis=-1)
    types=y[lookup]
    if (types!=types[:,:1]).any()or (types.sum(2)!=k).any():raise ValueError('Inconsistent repeated roles')
    rng=np.random.default_rng(seed)
    cells=np.asarray(rectangles(R))
    window=cells[rng.integers(len(cells),size=C)]
    u=[];v=[]
    for d in types[:,0]:
        g=np.r_[rng.choice(np.flatnonzero(d),1),rng.choice(np.flatnonzero(1-d),m-1,replace=False)]
        u.append(g);v.append(np.setdiff1d(np.arange(n),g))
    sel=lookup[np.arange(C)[:,None],window]
    query=np.take_along_axis(sel[:,:2],np.asarray(u)[:,None],axis=-1).transpose(1,0,2)
    replaced=np.take_along_axis(sel,np.asarray(v)[:,None],axis=-1).transpose(1,0,2)
    base=~exclude(r['run'],r['tick'],sel,r['width'])
    assert not base[query].any()and not base[replaced].any()
    for j,rows in enumerate(replaced):
        touching=exclude(r['run'],r['tick'],rows,r['width'])
        if any(touching[u].any()for s,u in enumerate(query)if j!=s):
            raise ValueError('Remote control touches a held interval. Verify inter-command gaps.')
    return base,query,replaced,window
