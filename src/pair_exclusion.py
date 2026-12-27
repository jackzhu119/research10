"""Predict the within-decision effects of a fixed overlap exclusion probe.

This is a design audit. It takes labeled roles to quantify opportunity,
not a method for fitting a model on test examples. Scores must be computed
independently, using only training labels for each isolated test query.
"""
import numpy as np


def overlap(t,span):
    """Closed permitted lag. Use width - 1 for any shared discrete sample."""
    t=np.asarray(t)
    if t.ndim!=1 or t.dtype.kind not in 'fiu' or not np.isfinite(t).all()or np.any(t[1:]<=t[:-1]):
        raise ValueError('strictly ordered onsets')
    if not 0<=span<np.inf:raise ValueError('nonnegative span')
    a=np.abs(t.astype(float)[:,None]-t.astype(float)[None,:])<=span
    np.fill_diagonal(a,False)
    return a


def bounds(a):
    """Ensure that every edge spans a clique in the supplied vertex order."""
    if a.ndim!=2 or a.dtype!=bool or a.shape[1]!=len(a)or np.any(a.diagonal())or not np.array_equal(a,a.T):
        raise ValueError('undirected simple graph')
    z=np.triu(a,1)
    ix=np.arange(len(a))
    last=z.sum(1)+ix
    if (np.diff(last)<0).any()or not np.array_equal(z,(ix[:,None]<ix)&(ix<=last[:,None])):
        raise ValueError('not a proper interval ordering')
    return last


def side(roles,a,q):
    """F[i,j] = reach a training positive to the right of i, force j held.

    Other sites are independently held with probability q. From a reachable
    site i, skip through held sites to the nearest training site l. If l is
    past the neighborhood of i it is impossible to reach any later site.
    Otherwise take immediate success if l is positive and F[l,j] if not.
    Weights p*q**(l-i-1) vanish for l=j. If i<j<l the geometric factor
    must omit j, dividing by q. The diagonal just leaves future sites free.
    """
    end=bounds(a)
    n=len(a);v=np.zeros((n,n))
    w=(1-q)*q**np.arange(n,dtype=float)
    for i in range(n-2,-1,-1):
        r=end[i]-i
        if not r:continue
        part=slice(i+1,i+r+1)
        val=w[:r,None]*np.where(roles[part,None],1.,v[part])
        v[i]=val.sum(0)
        # For j in this neighborhood subtract l=j and reweight l>j.
        x=val[:,part]
        v[i,part]-=np.diag(x)
        v[i,part]+=(1/q-1)*np.tril(x,-1).sum(0)
    return v


def forecast(y,a,q=.2):
    """Pair-weighted AUC conditional on a pair in the same held fold.

    For binary scores U_i,U_j the pair credit is (1+U_i-U_j)/2.
    Dependence of the two scores, including shared training neighbors,
    is immaterial. Marginal success uses the other endpoint forced held.
    This result is not the expectation of a mean of fold-wise ratios.
    """
    z=np.asarray(y);a=np.asarray(a)
    if not 0<q<=1 or z.dtype!=bool or z.shape!=(len(a),)or not (z.any()and (~z).any()):
        raise ValueError('boolean roles and a nondegenerate task')
    right=side(z,a,q)
    left=side(z[::-1],a[::-1,::-1],q)[::-1,::-1]
    safe=(1-right)*(1-left)
    d=(a&z[None,:]).sum(1)
    direct=q**(d[:,None]-(a&z[None,:]))
    pos=np.flatnonzero(z);neg=np.flatnonzero(~z)
    def avg(x):
        return .5+.5*(np.mean(x[np.ix_(pos,neg)])-np.mean(x[np.ix_(neg,pos)]))
    return dict(direct=avg(direct),chain=avg(safe),keep=float(np.mean((1-q)**a.sum(1))),
                pairs=len(pos)*len(neg),edges=int(a.sum()//2))


def purge(parts,edge,nfolds):
    """Each row is a split. Count valid training slots for all folds combined."""
    p=np.atleast_2d(parts)
    if p.dtype.kind not in 'iu'or p.shape[1]!=len(edge)or nfolds<2 or nfolds>63 or np.any((p<0)|(p>=nfolds)):
        raise ValueError('invalid partition')
    # A row may train in every fold except its own and those of its neighbors.
    mark=np.left_shift(np.uint64(1),p.astype(np.uint64))
    use=mark.copy()
    a,b=np.nonzero(edge)
    np.bitwise_or.at(use,(slice(None),a),mark[:,b])
    counts=np.zeros(use.shape,dtype=int)
    for f in range(nfolds):counts+=((use>>np.uint64(f))&np.uint64(1)).astype(int)
    return (nfolds-counts).sum(1)


def _direction(train,z,a):
    """Vectorized left-to-right evaluation. A training gap starts a new component."""
    time=np.arange(len(a))
    lo=time-np.tril(a,-1).sum(1)
    def prior(m):
        b=np.maximum.accumulate(np.where(m,time,-1),axis=1)
        return np.column_stack([np.full(len(b),-1),b[:,:-1]])
    prev=prior(train)
    lastpositive=prior(train&z)
    first=prior(train&(prev<lo))
    return lastpositive>=lo,(prev>=lo)&(lastpositive>=first)&(lastpositive>=0)


def replay(y,a,part,folds=5):
    """Vectorized scores for repeated partitions. No held item acts as a bridge."""
    z=np.asarray(y)
    p=np.atleast_2d(part)
    if z.shape!=(len(a),)or z.dtype!=bool or p.shape[1]!=len(z)or p.dtype.kind not in 'iu'or np.any((p<0)|(p>=folds)):
        raise ValueError('shape or dtype')
    bounds(a)
    mask=(p[:,None,:]!=np.arange(folds)[None,:,None]).reshape(-1,len(z))
    left=_direction(mask,z,a)
    right=_direction(mask[:,::-1],z[::-1],a[::-1,::-1])
    answer=np.stack([~(u|v[:,::-1])for u,v in zip(left,right)],axis=2)
    return answer[~mask].reshape(len(p),-1,2)[np.arange(len(p))[:,None],np.argsort(np.argsort(p,axis=1,kind='stable'),axis=1)]


def totals(y,part,safe,folds=5):
    """Pooled held pairs within each decision, never compare different folds."""
    z=np.asarray(y);p=np.atleast_2d(part);x=np.asarray(safe)
    if x.shape[:2]!=p.shape or p.shape[1]!=len(z)or x.dtype!=bool:raise ValueError('shape')
    tr=np.arange(len(p))[:,None]*folds+p
    def mass(w):
        return np.bincount(tr.ravel(),weights=w.ravel(),minlength=len(p)*folds).reshape(len(p),folds)
    j=np.broadcast_to(z,p.shape)
    pos=mass(j);neg=mass(~j)
    pairs=pos*neg
    scores=[]
    for u in x.transpose(2,0,1):
        delta=mass(j&u)*neg-mass(~j&u)*pos
        scores.append(.5*(pairs+delta).sum(1))
    return np.array(scores).T,pairs.sum(1)
