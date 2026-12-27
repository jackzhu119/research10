"""Maximum event mass subject to exact reciprocal comparisons of fixed states.

Every scored positive row i has a state s[i] and a set A[i] of negative
states eligible for comparison. A unit of row mass may be divided among
its eligible negatives. The state-by-state matrix of mass must be symmetric.
The model score must be frozen before evaluation. This is an offline
evaluation rule. It is not applied to train a predictor with held roles.

Given symmetry, the two directions at any given pair of states can be
coupled (ordinary transportation), creating nonnegative symmetric edge
weights on the event graph. Edge i--j is possible iff j's state is eligible
in i AND conversely. Row capacities are one. Conversely those edge weights
produce reciprocal comparisons. A symmetric fractional allocation is
feasible on two bipartite copies of the graph. Every bipartite matching
can be averaged with its transpose, retaining its entire mass under our
row convention. Thus the optimum equals a usual bipartite matching size.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def support(states,negative):
    a=np.asarray(negative);t=np.asarray(states)
    if a.ndim!=2 or a.dtype!=bool or t.dtype.kind not in 'iu' or t.shape!=(len(a),):
        raise ValueError('state and boolean alternative matrix')
    if (t<0).any()or (t>=a.shape[1]).any()or a[np.arange(len(a)),t].any():
        raise ValueError('invalid state or self-comparison')
    return t,a


def certify(edge):
    """Upper witness via deficiency of reachable left vertices."""
    n=len(edge)
    q=maximum_bipartite_matching(csr_matrix(edge),perm_type='column')
    valid=q>=0
    if len(np.unique(q[valid]))!=valid.sum()or not edge[valid,q[valid]].all():raise ValueError('matching')
    reached=~valid
    while True:
        neighbors=edge[reached].any(0)
        if not np.isin(np.flatnonzero(neighbors),q[valid]).all():raise ValueError('augmenting path')
        nxt=reached|(valid&neighbors[np.maximum(q,0)])
        if np.array_equal(reached,nxt):break
        reached=nxt
    if reached.sum()-neighbors.sum()!=n-valid.sum():raise ArithmeticError('duality')
    return q,reached,neighbors


def plan(states,negative):
    """Maximal neutral mass. Averages ties in identical state/opportunity cells."""
    t,a=support(states,negative)
    n=len(t)
    if not n:return np.zeros_like(a,dtype=float),dict(total=0,retained=0,left=0,neighbors=0)
    group=np.column_stack((t,a.astype(int)))
    _,key=np.unique(group,axis=0,return_inverse=True)
    key=key.ravel()
    ix=np.argsort(key,kind='stable')
    possible=a[ix][:,t[ix]]
    match,left,right=certify(possible&possible.T)
    i=ix[match>=0];j=ix[match[match>=0]]
    flow=np.zeros(a.shape,float)
    np.add.at(flow,(i,t[j]),.5)
    np.add.at(flow,(j,t[i]),.5)
    agg=np.zeros((key.max()+1,a.shape[1]))
    np.add.at(agg,key,flow)
    mass=(agg/np.bincount(key)[:,None])[key]
    if (mass.sum(1)>1+1.e-12).any()or np.any(mass[~a]):
        raise ArithmeticError('ineligible allocation')
    check=np.zeros((a.shape[1],a.shape[1]))
    np.add.at(check,t,mass)
    np.testing.assert_allclose(check,check.T,atol=1.e-12,rtol=1.e-12)
    np.testing.assert_allclose(mass.sum(),len(i),atol=1.e-12)
    return mass,dict(total=n,retained=len(i),left=int(left.sum()),neighbors=int(right.sum()))


def interval_capacity(c,r):
    """Closed form for ordered states that compare iff their distance > r.

    Hall deficiency on two copies is max_S |S|-|N(S)|. Replacing S by
    S minus N(S) cannot decrease this expression in an undirected graph,
    since no neighbor of the new set can be in S. Hence it suffices to use
    independent sets. Their positions span at most r. Filling all positions
    between the two extremes does not add neighbors. The support count
    below includes capacities, i.e. multiplicities of repeated positions.
    """
    c=np.asarray(c)
    if c.ndim!=1 or not c.size or c.dtype.kind not in 'iu' or np.any(c<0)or not isinstance(r,(int,np.integer)) or r<0:
        raise ValueError('nonnegative counts and radius')
    occ=np.flatnonzero(c)
    n=len(c);a=np.r_[0,np.cumsum(c.astype(np.int64))]
    best=0;witness=None
    for i in occ:
        for j in occ[(occ>=i)&(occ<=i+r)]:
            inside=a[j+1]-a[i]
            nearby=a[max(0,j-r)]+a[n]-a[min(n,i+r+1)]
            if inside-nearby>best:
                best=int(inside-nearby)
                witness=(int(i),int(j))
    return int(a[-1])-best,witness


def evaluate(t,scores,mass):
    """Same-state signal may differ by trial. Static state-only rules have AUC 1/2."""
    z=np.asarray(scores)
    if z.shape!=mass.shape or np.isnan(z).any()or np.any(mass<0):raise ValueError('scores or mass')
    total=mass.sum()
    if not total:return np.nan
    target=z[np.arange(len(t)),t][:,None]
    return float((mass*((target>z)+.5*(target==z))).sum()/total)
