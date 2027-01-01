"""Retrospective review at a fixed one-per-set capacity, with no target access."""
import numpy as np
from fractions import Fraction


def support(s,issued=None):
    """Uncertainty of top candidate or evidence against one issued candidate.

    Candidate scores use population SD within the same decision. No question,
    target, event role, participant, ordinal or recording ID enters this step.
    """
    s=np.asarray(s)
    if (s.ndim!=2 or not len(s)or s.shape[1]<2 or s.dtype.kind not in 'iuf'
            or not np.isfinite(s).all()):raise ValueError('Finite candidate scores required')
    x=s.astype(float)
    if issued is None:
        srt=np.sort(x,axis=1);num=srt[:,-2]-srt[:,-1]
    else:
        z=np.asarray(issued)
        if z.dtype.kind not in 'ui'or z.shape!=(len(s),)or(z<0).any()or(z>=s.shape[1]).any():
            raise ValueError('Need one observed valid choice per decision')
        m=x.copy();m[np.arange(len(s)),z]=-np.inf
        num=m.max(1)-x[np.arange(len(s)),z]
    sd=x.std(1)
    if not np.isfinite(sd).all()or not np.isfinite(num).all():raise ValueError('Rescale scores')
    return np.divide(num,sd,out=np.zeros_like(sd),where=sd>0)


def review(risk):
    """Review one item per set. Uniform tie credit for indistinguishable items."""
    x=np.asarray(risk)
    if x.ndim<1 or not x.size or x.dtype.kind not in 'biuf' or not np.isfinite(x).all():
        raise ValueError('Finite review scores required')
    sel=x==x.max(-1,keepdims=True)
    return sel/sel.sum(-1,keepdims=True)


def exact_tail(hits,width,observed):
    """P(sum correct flags >= observed) under uniform independent review."""
    z=np.asarray(hits)
    if (type(width)!=int or width<1 or type(observed)!=int or z.ndim!=1 or
        z.dtype.kind not in 'iu' or not len(z)or (z<0).any()or(z>width).any()or not 0<=observed<=len(z)):
        raise ValueError('Need valid per-set counts and total')
    p=[1]
    for h in z:
        a=int(h);b=width-a
        p=[p[0]*b]+[u*a+v*b for u,v in zip(p,p[1:])]+[p[-1]*a]
    assert sum(p)==width**len(z)
    return Fraction(sum(p[observed:]),sum(p))
