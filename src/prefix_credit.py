"""Identified sequence endpoints on frozen responses and feedback.

Let g(x, prefix) be a fixed greedy decoder. Its self-fed decisions agree
with decisions using the intended prefix through and including the first
error. All-correct file probability and the prefix length before failure
therefore do not require any unobserved language model calls. The claim
does not apply to behavior that changes responses after changed feedback.
"""
import numpy as np


def starts(correct):
    a=np.asarray(correct)
    if a.ndim<1 or not a.size or a.dtype.kind not in 'iub'or not np.isin(a,[0,1]).all():
        raise ValueError('Need binary correct flags within a nonempty sequence')
    t=a.astype(bool);keep=np.logical_and.accumulate(t,axis=-1)
    return dict(symbol=t.mean(-1),prefix=keep.mean(-1),full=keep[...,-1].astype(float),
         useful=keep.sum(-1),after=(t&~keep).sum(-1))


def assignment_success(matches):
    """Fraction of all n! whole-vector assignments yielding a perfect file.

    Exact subset recurrence for each binary compatibility matrix. Even
    for identical physical vectors their packet indices remain distinct.
    """
    m=np.asarray(matches)
    if (m.ndim<2 or not m.size or m.shape[-2]!=m.shape[-1] or m.shape[-1]>16
        or m.dtype.kind not in 'iub' or not np.isin(m,[0,1]).all()):
        raise ValueError('Use binary square indicators, length from 1 through 16')
    n=m.shape[-1];v=m.reshape(-1,n,n).astype(np.int64)
    dp=np.zeros((1<<n,len(v)),np.int64);dp[0]=1
    for mask in range(1,1<<n):
        i=mask.bit_count()-1
        j=mask
        while j:
            last=j&-j
            col=last.bit_length()-1
            dp[mask]+=dp[mask^last]*v[:,i,col]
            j-=last
    from math import factorial
    return (dp[-1]/factorial(n)).reshape(m.shape[:-2])


def scores(neural,prior,y):
    a=np.asarray(neural);p=np.asarray(prior);t=np.asarray(y)
    if (a.ndim!=2 or not a.size or a.shape[-1]<2 or p.ndim!=3 or not p.size or p.shape[1:]!=a.shape
      or a.dtype.kind!='f'or p.dtype.kind!='f'or not np.isfinite(a).all()or not np.isfinite(p).all()
      or t.dtype.kind not in 'iu'or t.shape!=(len(a),)or t.min()<0 or t.max()>=a.shape[1]):
        raise ValueError('One log score per key, one prior vector per known prefix and one valid truth')
    # axis order is model, intended slot, EEG packet, candidate
    q=(a[None,None]+p[:,:,None]).argmax(-1)
    hit=q==t[None,:,None]
    x=np.diagonal(hit,axis1=-2,axis2=-1)
    return dict(**starts(x),sham_file=assignment_success(hit),
                sham_symbol=hit.mean((1,2))),hit


def envelope(hit,known):
    a=np.asarray(hit);b=np.asarray(known)
    if (a.shape!=b.shape or a.ndim<1 or not a.size or
        a.dtype.kind!='b' or b.dtype.kind!='b' or np.any(b[...,1:]&~b[...,:-1])):
        raise ValueError('A boolean trace and a contiguous observed prefix required')
    return dict(lower=(a&b).mean(axis=-1),upper=(a|~b).mean(axis=-1),
                observed=b.mean(axis=-1),fallback=a.mean(axis=-1))


def replay(neural,lookup,alphabet,logged=None):
    """Apply a function of the available history. Takes no target symbols.

    lookup maps prefixes to a log prior for one model. At a missing lookup
    return the fixed neural-only default and mark current and all remaining
    slots unresolved. If logged is given, use that history instead.
    """
    a=np.asarray(neural)
    if (a.ndim!=2 or not a.size or a.dtype.kind!='f'or not np.isfinite(a).all()
        or len(alphabet)!=len(set(alphabet))or len(alphabet)!=a.shape[1] or a.shape[1]<2):
        raise ValueError('Need distinct labels and log scores')
    if logged is not None:
        o=np.asarray(logged)
        if o.shape!=(len(a),)or o.dtype.kind not in 'iu'or o.min()<0 or o.max()>=a.shape[1]:
            raise ValueError('Need a valid observed choice per step')
    keys='';keep=True;pred=[];known=[]
    for j,z in enumerate(a):
        keep=keep and keys in lookup
        if keep:
            g=np.asarray(lookup[keys])
            if g.shape!=z.shape or g.dtype.kind!='f'or not np.isfinite(g).all():
                raise ValueError('Malformed prior')
            current=z+g
        else:current=z
        pred.append(int(np.argmax(current)));known.append(keep)
        keys+=alphabet[pred[-1]if logged is None else o[j]]
    return np.array(pred),np.array(known,bool)
