"""Exact top-one audit when the evaluated alternatives depend on the target.

Let C_i denote the items considered when i is the correct answer. A score
vector is fixed across all possible answers. Test statistics that depend on
the observed choice set are outside this theorem.

With strict scores, simultaneous successes S require that i precede j on
every arc i -> j in the comparison graph induced by S (j in C_i, j != i).
This condition is sufficient: place a topological ordering of S first.
So the sharp upper bound is the weight of the heaviest induced acyclic
subset. Uniform tie credit averages strict orders; it cannot raise the
bound. A top-down recursion chooses the highest remaining vertex and
deletes every other vertex which now cannot win.

For score invariance, swap i and j at the top. The change in expected
success is p_i [j in C_i] - p_j [i in C_j]. Hence any comparison within
the positive support must be reciprocal and equally weighted, and an item
with zero mass can never displace a possible answer. Repeat the swap with
any other item k ahead. When i and j interact, these contributions balance
for every k only if C_i and C_j are identical. Conversely, in disjoint
equal-weight complete blocks every ranking contributes the same sum of
one per-item weight from each block. This applies to ties as well.
"""
from functools import lru_cache
import numpy as np


def specification(C,p):
    c=np.asarray(C)
    v=np.asarray(p,float)
    if v.ndim!=1 or c.dtype!=bool or c.shape!=(len(v),len(v)) or not np.isfinite(v).all():
        raise ValueError('square boolean inclusion matrix and finite prior vector')
    if (v<0).any()or abs(v.sum()-1)>1.e-12 or not c.diagonal()[v>0].all():
        raise ValueError('each possible answer must be in its own list')
    return c,v


def invariant(C,p):
    """Exact equality of the supplied weights, no equivalence threshold."""
    c,v=specification(C,p)
    for i in np.flatnonzero(v>0):
        b=np.flatnonzero(c[i])
        if (v[b]!=v[i]).any()or np.any(c[b]!=c[i]):return False
    return True


def ceiling(C,p):
    """Return the exact maximal mass and a witnessing order for small designs.

    The subset recursion is exponential in the worst case. For a regular
    radius use radius_bound instead.
    """
    c,v=specification(C,p)
    m=np.flatnonzero(v>0)
    a=c[np.ix_(m,m)]
    n=len(m)
    conflicts=[sum(1<<int(h)for h in np.flatnonzero(a[:,j]))for j in range(n)]
    @lru_cache(None)
    def rec(mask):
        if mask==0:return 0.,()
        best=-1.
        bits=mask
        while bits:
            u=bits&-bits
            j=u.bit_length()-1
            h,seq=rec(mask&~conflicts[j])
            weight=h+v[m[j]]
            if weight>best:
                best=weight
                prefix=(m[j],)+seq
            bits^=u
        return best,prefix
    top,winners=rec((1<<n)-1)
    order=np.array(winners+tuple(i for i in range(len(v))if i not in winners),int)
    return top,order


def radius_bound(p,r):
    """Symmetric omissions <=r positions from truth. Eligible positions consecutive.

    Simultaneous winners must be separated by <=r, so they are contained
    in some r+1 consecutive interval. Every interval is attainable by
    placing all its items first. The bound holds for any specified prior.
    """
    v=np.asarray(p,float)
    if v.ndim!=1 or not len(v)or not np.isfinite(v).all()or (v<0).any()or abs(v.sum()-1)>1.e-12:
        raise ValueError('probabilities')
    if not isinstance(r,(int,np.integer))or r<0:raise ValueError('omission radius')
    return float(np.convolve(v,np.ones(min(r+1,len(v))),mode='valid').max())


def designs(n,r):
    """Possible positions are those with r surrounding slots on each side."""
    if not isinstance(n,(int,np.integer))or not isinstance(r,(int,np.integer))or r<0 or n<=2*r+1:
        raise ValueError('need at least two plausible positions')
    i=np.arange(n)
    eligible=(i>=r)&(i<n-r)
    distance=np.abs(i[:,None]-i)
    variable=(distance>r)|(distance==0)
    balanced=np.broadcast_to(eligible,(n,n)).copy()
    blocked=balanced&(distance%(r+1)==0)
    allslots=np.ones((n,n),bool)
    return eligible,dict(selected=variable,fixed=balanced,all=allslots,blocked=blocked)


def rates(scores,available,eligible):
    """Top-one and rank credit at each possible answer in the same score vector."""
    x=np.asarray(scores,float)
    c=np.asarray(available)
    active=np.asarray(eligible)
    if x.ndim<1 or c.shape!=(x.shape[-1],)*2 or c.dtype!=bool or active.dtype!=bool or active.shape!=(x.shape[-1],):
        raise ValueError('candidate graph and scores')
    if not active.any()or not np.isfinite(x).all() or not c.diagonal()[active].all():raise ValueError('finite test')
    q=x[...,active,None]
    z=x[...,None,:]
    present=c[active]
    ties=((z==q)&present).sum(-1)
    higher=((z>q)&present).sum(-1)
    rivals=present.sum(1)-1
    auc=1-np.divide(higher+.5*(ties-1),rivals,where=rivals>0,out=np.full(higher.shape,np.nan))
    return (higher==0)/ties,auc
