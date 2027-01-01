"""Finite alignment control for choosing one decision to review.

Condition on each observed design, score sequence and device action.
The reference sample space is independent uniform cyclic offsets within
each decision. It is a *control*, not necessarily a permutation null.
A closed-loop display may encode the original score path. A rotated
path need not be one the system would ever have produced.
"""
from fractions import Fraction
from math import lcm, prod
import numpy as np
from command_review import support


def offsets(margins, design, issued):
    """Return risks for shifts 0,...,T-1 without reading an intended target."""
    z=np.asarray(margins)
    d=np.asarray(design)
    if (z.ndim!=1 or not len(z) or z.dtype.kind not in 'fiu' or not np.isfinite(z).all()
            or d.ndim!=2 or len(d)!=len(z) or d.shape[1]<2 or d.dtype.kind not in 'biuf'
            or not ((d==0)|(d==1)).all() or not d.any(1).all()):
        raise ValueError("One finite margin and non-empty binary display per flash required")
    if type(issued) is not int or not 0<=issued<d.shape[1]:
        raise ValueError("Expected one integer issued index, starting at zero")
    # O(T) storage for the shift indices per row, and bounded batches
    # of BLAS products. Compute zero-shift with the same code as the rest.
    q=np.arange(len(z))
    parts=[]
    for k in range(0,len(z),256):
        x=z[(q[None,:]-q[k:k+256,None])%len(z)]
        v=x.astype(float)@d.astype(float)
        parts.append(support(v,np.full(len(x),issued)))
    return np.concatenate(parts)


def _checked(supports):
    a=[np.asarray(v)for v in supports]
    if (not a or any(t.ndim!=1 or t.dtype.kind not in 'ifu' or not t.size
                     or not np.isfinite(t).all()for t in a)):
        raise ValueError("Need a nonempty, finite distribution per action")
    return [np.sort(t)for t in a]


def review_probability(supports):
    """Exactly average the choice of the largest score over all combinations.

    For a proposed decision with score x, another has L outcomes below and
    E equal. The lower/equal product polynomial has coefficients counting
    the other configurations by the number k tying with the proposal.
    Integrating t^k over [0,1] supplies tie credit 1/(k+1). Weights and
    terms are integers through to the final rational normalization.
    Costs O(n^2 * sum support sizes) for n decisions, not the product of
    support sizes. Ties are exact in the supplied finite arrays.
    """
    a=_checked(supports)
    n=len(a)
    common=lcm(*range(1,n+1))
    denom=common*prod(map(len,a))
    out=[]
    for i,v in enumerate(a):
        grid,counts=np.unique(v,return_counts=True)
        lower=[];equal=[]
        for j,w in enumerate(a):
            if i==j:continue
            left=np.searchsorted(w,grid,'left')
            lower.append(left.tolist())
            equal.append((np.searchsorted(w,grid,'right')-left).tolist())
        total=0
        for h,c in enumerate(counts.tolist()):
            p=[c]
            for low,eq in zip(lower,equal):
                l,e=low[h],eq[h]
                if l==e==0:
                    p=[];break
                if e:
                    p=[u*l+v*e for u,v in zip(p+[0],[0]+p)]
                else:
                    p=[u*l for u in p]
            total+=sum(z*(common//k)for k,z in enumerate(p,1))
        out.append(Fraction(total,denom))
    if sum(out)!=1:raise ArithmeticError("Review probability lost mass")
    return tuple(out)


def pair_probability(supports):
    """P(i outranks j), splitting ties uniformly, independently drawn shifts."""
    a=_checked(supports)
    out=np.full((len(a),len(a)),.5)
    for i,v in enumerate(a):
        for j,w in enumerate(a[:i]):
            wins=sum(int(np.searchsorted(w,v,k).sum())for k in ['left','right'])
            out[i,j]=wins/(2*len(v)*len(w))
            out[j,i]=1-out[i,j]
    return out


def alternatives(x,issued):
    """Unscaled rival gap and uncalibrated negative log softmax of output."""
    x=np.asarray(x)
    support(x,issued)  # same domain, including valid issued indices
    x=x.astype(float)
    q=np.arange(len(x))
    d=x-x[q,issued,None]
    l=np.logaddexp.reduce(d,axis=1)
    d[q,issued]=-np.inf
    return d.max(1),l
