"""Candidate group splits for anonymous clips and an independent time audit.

Blind reconstruction is only a grouping proposal. Validate it against run,
sample interval, and experimental-unit metadata whenever available. Neither
non-identical copies nor unknown recording drift are ruled out by a negative
exact-match test. Use the original experiment's group identifiers in preference
to guesses. This module never accepts task or target labels.
"""
import numpy as np


def blind(count,chains,block,folds=5,seed=0):
    """Whole ordered blocks of recovered chains, plus one fallback block.
    The block must divide the chain width. To keep whole characters set it
    to chain width. Never split an unrecovered clip bank into tiny groups.
    """
    x=np.asarray(chains)
    if (x.ndim!=2 or x.dtype.kind not in 'iu' or
            any(type(z)!=int or z<1 for z in (count,block,folds)) or
            folds<2 or not x.shape[1] or x.shape[1]%block or
            (x.size and (x.min()<0 or x.max()>=count or np.unique(x).size!=x.size))):
        raise ValueError('Need valid disjoint chain indices, block length and folds')
    rows=x.reshape(-1,block)
    group=np.full(count,len(rows),int)
    group[rows]=np.arange(len(rows))[:,None]
    freq=np.bincount(group)
    if len(freq)<folds:raise ValueError('Too few independent groups for these folds')
    rng=np.random.default_rng(seed)
    ids=rng.permutation(len(freq))
    order=ids[np.argsort(-freq[ids],kind='stable')]
    filled=np.zeros(folds,int)
    plan=np.full(len(freq),-1,int)
    for i in order:
        j=filled.argmin()
        plan[i]=j
        filled[j]+=freq[i]
    return plan[group],group


def contact(run,start,fold,width):
    """Flag any held window touching training, count cross-fold pairs once.
    Equal-width, stride-one time intervals [start,start+width) within run.
    """
    r,t,f=map(np.asarray,(run,start,fold))
    if (r.ndim!=1 or r.shape!=t.shape or r.shape!=f.shape or not len(t)
            or any(v.dtype.kind not in 'uiU'for v in (r,f)) or t.dtype.kind not in 'iu'
            or type(width)!=int or width<1 or width>2**61 or t.max()>2**61 or t.min()<0):
        raise ValueError('Need valid run IDs, nonnegative sample indices, folds and width')
    hit=np.zeros(len(r),np.int64)
    t=t.astype(np.int64)
    for k in np.unique(r):
        ix=np.flatnonzero(r==k)
        for j in np.unique(f[ix]):
            test=ix[f[ix]==j]
            train=np.sort(t[ix[f[ix]!=j]])
            hit[test]=np.searchsorted(train,t[test]+width)-np.searchsorted(train,t[test]-width,side='right')
    if hit.sum()%2:raise ArithmeticError('Unpaired overlap')
    return hit,int(hit.sum()//2)


def cut(fold,unit):
    """Number of split experimental units and exposed rows, contiguous units."""
    f=np.asarray(fold)
    if f.ndim!=1 or f.dtype.kind not in 'uiU' or type(unit)!=int or unit<1 or len(f)%unit:
        raise ValueError('Need one fold per row, in original order, and complete units')
    g=f.reshape(-1,unit)
    count=int(np.any(g!=g[:,:1],axis=1).sum())
    return count,count*unit
