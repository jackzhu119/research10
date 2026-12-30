"""Research utilities for choosing and refitting a bipolar ERP derivation.

Use complete labelled *calibration* commands. Each epoch is one flash,
channels are measured sites in declared order, each feature is a mean
within one of twelve successive 50 ms bins. Use the acquisition clock and
external grouping checks before this step. A shared reference cancels on
differencing. Do not mix gain scales, channel orders or command protocols.
No outcome from an assessment command enters the selection.
"""
from itertools import combinations
import numpy as np
from flash_lda import head,moments,margin
from count_ledger import pairs,rate


def features(x):
    a=np.asarray(x)
    if (a.ndim!=3 or not a.shape[0] or a.shape[1]<2 or a.shape[-1]!=12
        or a.dtype.kind not in 'fiu' or not np.isfinite(a).all()):
        raise ValueError('Expected finite flash x site x 12 bin means')
    return a.astype(float,copy=False)


def means(x,hz):
    """Compute [0,600 ms) bin means before temporal centering.
    First sample is at stimulus onset. No channel-wise filtering is implied.
    """
    z=np.asarray(x)
    if type(hz)!=int or not 20<=hz<=100000 or z.ndim!=3 or z.dtype.kind not in 'fiu':
        raise ValueError('Expected epochs and integer sampling frequency')
    cuts=(np.arange(13)*hz+19)//20
    if z.shape[-1]<cuts[-1]:raise ValueError('Need the full 600 ms interval')
    return features(np.stack([z[...,a:b].mean(-1,dtype=float)for a,b in zip(cuts,cuts[1:])],-1))


def centered(z):
    return z-z.mean(-1,keepdims=True)


def difference(x):
    """Two physical sites only, in prescribed order."""
    z=features(x)
    if z.shape[1]!=2:raise ValueError('Use exactly the two prescribed sites in order')
    return centered(z[:,0]-z[:,1])


def label(y,n):
    v=np.asarray(y)
    if v.shape!=(n,)or v.dtype.kind not in 'biu'or set(v)!={0,1}:
        raise ValueError('Need one binary role per flash, with both classes represented')
    return v.astype(int)


def refit(x,y):
    """New labelled calibration of two sites. Returns a 12-vector and intercept."""
    z=difference(x)
    return head(moments(z,label(y,len(z))))


def evaluate(x,model):
    """Return signed margins, larger for target flashes. Use the same site order."""
    w,b=model
    if np.shape(w)!=(12,)or np.ndim(b)or not np.isfinite(w).all()or not np.isfinite(b):
        raise ValueError('Expected finite temporal weights and scalar bias')
    return margin((w,b),difference(x))


def commands(v,n):
    c=np.asarray(v)
    if c.shape!=(n,)or c.dtype.kind not in 'iu' or np.min(c)<0:
        raise ValueError('Need one nonnegative integer command ID per flash')
    _,first,block=np.unique(c,return_index=True,return_inverse=True)
    return np.argsort(np.argsort(first))[block]


def folds(command,seed=721,run=None):
    """Generate the eight balanced 5-fold whole-command plans for a new record."""
    block=commands(command,len(command))
    m=block.max()+1
    if m<5:raise ValueError('Need at least 5 calibration commands')
    r=np.zeros(len(block),int)if run is None else commands(run,len(block))
    heads=r[np.unique(block,return_index=True)[1]]
    if not np.array_equal(heads[block],r):raise ValueError('A command crosses runs')
    f=[]
    for j in range(8):
        gen=np.random.default_rng([seed,j])
        label=np.arange(m)%5
        for h in np.unique(heads):
            keep=heads==h
            label[keep]=gen.permutation(label[keep])
        f.append(label[block])
    return np.stack(f)


def selection(x,y,command,plans=None,seed=721,run=None):
    """Return index pairs, eight fold-mean AUCs per pair, tie weights.
    Calibration AUC is a selection criterion, never an independent test.
    """
    a=features(x)
    z=label(y,len(a));c=commands(command,len(a))
    f=folds(c,seed,run)if plans is None else np.asarray(plans)
    if f.shape!=(8,len(a))or f.dtype.kind not in 'iu':
        raise ValueError('Expected eight 5-fold assignments')
    idx=np.unique(c,return_index=True)[1]
    if not np.array_equal(f[:,idx][:,c],f):
        raise ValueError('One command appears in multiple folds')
    if any(set(z[c==k])!={0,1}for k in range(len(idx))):
        raise ValueError('Incomplete labelled calibration command')
    edges=np.array(list(combinations(range(a.shape[1]),2)))
    v=np.zeros((8,len(edges)))
    for j,split in enumerate(f):
        if set(split)!=set(range(5)):raise ValueError('All five folds required')
        for h in range(5):
            held=split==h
            u=z[held];neg=np.zeros(len(u),int)
            for t,(p,q)in enumerate(edges):
                delta=a[:,p]-a[:,q]
                w=head(moments(delta[~held],z[~held]))
                v[j,t]+=rate(pairs(u,margin(w,delta[held]),neg))/5.
    m=v.mean(0);keep=m>=m.max()-1.e-12
    return edges,v,keep/keep.sum()


def choose(x,y,command,plans=None,seed=721,run=None):
    """Use measured bin means. Center time within each site, then select."""
    return selection(centered(features(x)),y,command,plans,seed,run)


def unit(w):
    """Center and normalize directions. Only for fixed equal counts per symbol."""
    a=np.asarray(w,dtype=float)
    if a.ndim<1 or a.shape[-1]!=12 or not a.size or not np.isfinite(a).all():
        raise ValueError('Expected 12 finite weights per row')
    c=centered(a)
    m=np.linalg.norm(c,axis=-1,keepdims=True)
    if not np.all(np.isfinite(m)&(m>0)):raise ValueError('No temporal contrast')
    return c/m


def temporal_map(source,destination):
    """Equal-person, equal-pair orthogonal map on the centered time basis.
    Both arrays are donors x identical site pairs x 12 temporal weights.
    The destination must contain only calibration data from paired donors.
    """
    from scipy.linalg import helmert
    x=unit(source);y=unit(destination)
    if x.shape!=y.shape or x.ndim!=3:raise ValueError('Unmatched directions')
    h=helmert(12)
    z=(x.reshape(-1,12)@h.T).T@(y.reshape(-1,12)@h.T)
    if np.linalg.matrix_rank(z)!=11:raise ValueError('Rank deficient paired directions')
    u,_,v=np.linalg.svd(z,full_matrices=False)
    return h.T@u@v@h
