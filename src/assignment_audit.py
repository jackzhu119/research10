"""Exact design audit for repeated symbols, NumPy only.

count[b,j] counts visible presentations of symbol j in block b. The design
must instruct each symbol at most once across the included blocks. The
quota is the known number of presentations of an instructed symbol.
Never derive an allowed mask from the answer. An assignment is a distinct
target per block. Resampling is over visits, not over these assignments.
"""
from functools import lru_cache
from itertools import permutations
import numpy as np


@lru_cache(None)
def options(n,k):
    if not 1<=n<=k<=7:
        raise ValueError('expected 1 to 7 symbols with at least as many symbols as blocks')
    words=np.array(list(permutations(range(k),n)),dtype=int)
    v=np.eye(k)[words]
    words.setflags(write=False)
    v.setflags(write=False)
    return words,v


def constraints(count,quota):
    x=np.asarray(count)
    if x.ndim!=2 or x.dtype.kind not in 'iu' or (x<0).any():
        raise ValueError('nonnegative integer counts required')
    if not isinstance(quota,(int,np.integer)) or quota<=0:
        raise ValueError('invalid quota')
    n,k=x.shape
    words,_=options(n,k)
    ok=np.all(x[np.arange(n),words]==quota,axis=1)
    if not ok.any():raise ValueError('no joint assignment allowed by the stated protocol')
    return ok


def fraction(s):
    if s.ndim!=2 or not len(s):raise ValueError('invalid assignment score matrix')
    candidate=s>=s.max(1,keepdims=True)-1.e-10
    w=candidate.sum(1,keepdims=True)
    if (w<1).any():raise ValueError('empty winner set')
    return candidate/w


def votes(evidence,allowed,placebo=False):
    """Return assignment probabilities. With placebo replay every common relabeling."""
    x=np.asarray(evidence,dtype=float)
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('finite block-by-symbol matrix')
    n,k=x.shape
    words,_=options(n,k)
    mask=np.asarray(allowed)
    if mask.shape!=(len(words),) or mask.dtype.kind!='b' or not mask.any():
        raise ValueError('expected a nonempty Boolean constraint')
    z=x[np.arange(n),words].sum(1)
    free=fraction(z[None,:])[0]
    joint=fraction(np.where(mask,z,-np.inf)[None,:])[0]
    out=dict(count=mask/mask.sum(),neural=free,joint=joint)
    if placebo:
        if k>6:raise ValueError('use a smaller roster for exhaustive placebo')
        p,_=options(k,k)
        # Index each row by the fixed physical symbol after a single common
        # permutation of the evidence columns. The physical mask stays fixed.
        t=x[np.arange(n),p[:,words]].sum(2)
        if not np.array_equal(t[0],z):raise ValueError('identity replay')
        out['placebo_neural']=fraction(t).mean(0)
        out['placebo_joint']=fraction(np.where(mask,t,-np.inf)).mean(0)
    return out


def certify(count,quota):
    """A worst-case lower bound over every truth consistent with the design.

    Forced blocks do not require a distributional model. For the uniform
    feasible-assignment reader the worst possible credit is the smallest
    inner product of its blockwise votes with a feasible assignment.
    """
    n,k=np.asarray(count).shape
    allowed=constraints(count,quota)
    words,basis=options(n,k)
    h=basis[allowed]
    support=(h.sum(0)>0).sum(1)
    marginal=h.mean(0)
    uniform=(h*marginal).sum((1,2))/n
    return dict(blocks=n,choices=k,paths=int(allowed.sum()),
                forced=int((support==1).sum()),uniform_worst=float(uniform.min()),
                uniform_best=float(uniform.max()),truth_averaged=float(uniform.mean()),
                min_any_feasible=float((h.reshape(len(h),-1) @ h.reshape(len(h),-1).T).min()/n))


def credit(prob,truth,k):
    y=np.asarray(truth)
    if y.ndim!=1 or y.dtype.kind not in 'iu':raise ValueError('integer truth key')
    n=len(y)
    words,A=options(n,k)
    p=np.asarray(prob,dtype=float)
    if (p.shape!=(len(A),) or not np.isfinite(p).all() or (p<0).any()
            or not np.isclose(p.sum(),1.,rtol=0,atol=1.e-10)):
        raise ValueError('invalid assignment weights')
    match=(words==y[None,:])
    if match.all(1).sum()!=1:raise ValueError('truth violates protocol')
    return float(p@match.mean(1)),float(p[match.all(1)].sum())
