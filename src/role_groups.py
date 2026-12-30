"""When do training and held role vectors convey no information about each
other, conditional on a known flash-by-key incidence table?

A split is independent for every distribution of the commanded key iff at
most one fold contains varying rows. Sufficiency: one side of each cut is a
constant vector. Necessity: take a varying bit on each side. Pick two keys
differing in the first bit. If the second bit agrees, take any third key
with the other second bit and pair it with whichever of the original two
differs in bit one. A prior giving the two selected keys equal mass makes
both vectors perfectly informative about the same binary choice. Strictly
positive priors also witness dependence by continuity.

For a *uniform* key distribution, every edge of nonzero pair covariance
forces two binary rows into one block. If the resulting components have a
product law this is the finest independent partition. Zero pair covariance
alone would be insufficient (think of a parity constraint). The routines
concern one commanded key and do not detect reuse across commands or times.
"""
from collections import Counter
from math import prod
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata


def binary(a):
    x=np.asarray(a)
    if x.ndim!=2 or not all(x.shape) or x.dtype.kind not in 'iub' or not np.isin(x,[0,1]).all():
        raise ValueError('Need a nonempty binary flash by key incidence table')
    return x.astype(np.int64)


def witness(a,fold):
    """Return a row and key witness to dependence for some key distribution."""
    x=binary(a);f=np.asarray(fold)
    if f.shape!=(len(x),)or f.dtype.kind not in 'iuU':
        raise ValueError('Need one integer or string fold per row')
    ix=np.flatnonzero(np.any(x!=x[:,:1],axis=1))
    if not len(ix):return None
    i=ix[0]
    other=ix[f[ix]!=f[i]]
    if not len(other):return None
    j=other[0]
    u,v=np.where((x[i,:,None]!=x[i])&(x[j,:,None]!=x[j]))
    if not len(u):raise ArithmeticError('Missing witness')
    return int(i),int(j),int(u[0]),int(v[0])


def product(x,component):
    """Exact integer product-law check over the (uniform) finite key space."""
    x=binary(x);z=np.asarray(component)
    if z.shape!=(len(x),)or z.dtype.kind not in 'iuU':raise ValueError('One component per row')
    k=x.shape[1]
    codes=[]
    for c in np.unique(z):
        raw=np.packbits(x[z==c].T,axis=1)
        codes.append([r.tobytes()for r in raw])
    both=Counter(zip(*codes))
    marginal=list(map(Counter,codes))
    if prod(map(len,marginal))!=len(both):return False
    return all(n*k**(len(marginal)-1)==prod(r[v]for r,v in zip(marginal,s))for s,n in both.items())


def components(a):
    """Return component identifiers and whether they suffice under uniform keys."""
    x=binary(a);k=x.shape[1]
    varying=np.any(x!=x[:,0:1],axis=1)
    # Compress exact duplicates for the graph. Constant rows are free to stand alone.
    ix=np.flatnonzero(varying)
    if len(ix)==0:return np.arange(len(x)),True
    u,j=np.unique(x[ix],axis=0,return_inverse=True)
    count=u.sum(1)
    dep=k*(u@u.T)!=count[:,None]*count
    n,z=connected_components(dep,directed=False)
    result=np.empty(len(x),int)
    result[ix]=z[j.ravel()]
    result[~varying]=n+np.arange((~varying).sum())
    return result,n==1 or product(u,z)


def repetition(a,width):
    """Return exact per-key sums over all held repetitions. Known masks only.
    Candidate columns are never dropped on the basis of target labels.
    """
    x=binary(a)
    if type(width)!=int or width<2 or len(x)%width or len(x)<2*width:
        raise ValueError('Require at least two complete repetitions')
    r=len(x)//width
    bits=x.reshape(r,width,-1).transpose(0,2,1)
    s=bits.sum(2)
    d=s[:,:,None]+s[:,None,:]-2*(bits@bits.swapaxes(1,2))
    same=d==0
    modes={'none':np.ones_like(same),'next':np.roll(same,-1,axis=0),
           'others':d==d.sum(0,keepdims=True)}
    winners=[]
    for key,mask in modes.items():
        size=mask.sum(-1)
        hit=mask.astype(np.int64)@bits
        fixed=(hit==0)|(hit==size[:,:,None])
        if np.any(fixed&((hit>0)!=bits)):raise ArithmeticError('Excluded actual candidate')
        # Twice the AUC numerator from average ranks with tied cells.
        rank=(rankdata(hit,method='average',axis=-1)*2).astype(int)
        correct=(rank*bits).sum(2)-s*(s+1)
        robust=int(fixed.all(1).sum())
        winners.append(dict(mode=key,universal=robust,
           forced=fixed.sum((0,2)),entire=fixed.all(2).sum(0),
           unique=(size==1).sum(0),support=size.sum(0),
           pairs=(s*(width-s)).sum(0),twice=correct.sum(0)))
    return winners
