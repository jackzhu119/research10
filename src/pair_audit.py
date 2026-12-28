"""Exact expected AUC changes under random event splitting.

One graph per decision. Scores are fixed without using the resplit. The two
queries are conditioned on sharing a held fold. This produces a ratio of
expected counts, not a mean of per-fold ratios. Public, label-bearing
design audit only. For a realized prediction use only training roles.

Write A and B for positive training candidates adjacent to the positive
and negative query, removing both queries. For q=1/K and K iid folds,
u=q**|A|, v=q**|B|, w=q**|A union B|. These are the two probabilities of
no contact and their joint probability. Only u-w and v-w can change a
pair's ordering. If the graph blocks are disjoint, w=u*v and all pairs
of this type can be counted by weighted sorted ranks. Compute that
disjoint expression globally, subtract its within-block terms, and add
back the exact within-block terms using the shared neighbor counts.
"""
import numpy as np

FIELDS=('pairs','base','contact','gain','harm')


def _credit(d):
    return (d>0)+.5*(d==0)


def _ordered(x,y,xweight,yweight):
    """Weighted number of x victories with fractional ties."""
    j=np.argsort(y,kind='stable')
    z=y[j]
    s=np.r_[0.,np.cumsum(yweight[j])]
    a=s[np.searchsorted(z,x,'left')]
    b=s[np.searchsorted(z,x,'right')]
    return float(xweight@((a+b)/2))


def _independent(t,s,u,penalty):
    x,y=s[t],s[~t]
    a,b=u[t],u[~t]
    n=len(x)*len(y)
    if not n:return np.zeros(5)
    base=_ordered(x,y,np.ones_like(a),np.ones_like(b))
    direct=(n+len(y)*a.sum()-len(x)*b.sum())/2
    best=a.sum()*(1-b).sum()if np.isinf(penalty)else _ordered(x+penalty,y,a,1-b)
    worst=0. if np.isinf(penalty)else _ordered(x-penalty,y,1-a,b)
    return np.array([n,base,direct,best-_ordered(x,y,a,1-b),_ordered(x,y,1-a,b)-worst])


def _inside(t,s,g,k,q,penalty):
    if t.all() or not t.any():return np.zeros(5)
    a=g[t][:,t].astype(np.int64)
    b=g[~t][:,t].astype(np.int64)
    left=k[t,None]
    right=k[None,~t]-b.T  # forced-held positive cannot be in training
    both=left+right-a@b.T
    u=q**left;v=q**right;w=q**both
    if np.any(w>np.minimum(u,v)+1.e-14):raise ArithmeticError('invalid union')
    x=s[t,None];y=s[None,~t]
    z=_credit(x-y)
    best=1. if np.isinf(penalty)else _credit((x+penalty)-y)
    worst=0. if np.isinf(penalty)else _credit((x-penalty)-y)
    return np.array([z.size,z.sum(),(.5+.5*(u-v)).sum(),((u-w)*(best-z)).sum(),
                     ((v-w)*(z-worst)).sum()])


def rate(numbers):
    n,b,c,g,h=numbers
    if int(n)==0:return None
    return dict(pairs=int(n),base=b/n,contact=c/n,gain=g/n,harm=h/n,joint=(b+g-h)/n,
                change=(g-h)/n)


def assess(blocks,folds=5,penalty=np.inf):
    """Input sequence of tuples (positive bool, EEG score, boolean adjacency).

    Infinite penalty means lexicographic ranking, contact-free first and
    EEG to break ties. Finite penalties shift a one-sided comparison only.
    Each block must be complete, including all-target and target-free groups.
    """
    if not isinstance(folds,(int,np.integer)) or folds<2 or np.isnan(float(penalty)) or penalty<0:
        raise ValueError('at least two folds, nonnegative penalty')
    q=1./folds
    arrays=[];inside=np.zeros(5);subtract=np.zeros(5)
    for truth,score,graph in blocks:
        t=np.asarray(truth)
        s=np.asarray(score,dtype=np.float64)
        g=np.asarray(graph)
        if t.ndim!=1 or t.dtype!=bool or len(t)<1 or t.shape!=s.shape or not np.isfinite(s).all():
            raise ValueError('one finite score per binary role')
        if g.dtype!=bool or g.shape!=(len(t),len(t)) or g.diagonal().any() or not np.array_equal(g,g.T):
            raise ValueError('simple undirected adjacency matrix')
        if not np.isinf(penalty) and np.abs(s).max()>np.finfo(float).max-penalty:
            raise ValueError('score range')
        k=g[:,t].sum(1);u=q**k
        inside+=_inside(t,s,g,k,q,penalty)
        subtract+=_independent(t,s,u,penalty)
        arrays.append((t,s,u))
    if not arrays:raise ValueError('empty')
    t,s,u=[np.concatenate(z) for z in zip(*arrays)]
    outside=_independent(t,s,u,penalty)-subtract
    if not outside[0]:outside[:]=0.
    return {name:rate(x)for name,x in [('within',inside),('between',outside),('all',inside+outside)]}


def contacts(edges,train,positive,n):
    """One Boolean per row, using only the known training labels, no other test rows."""
    i=np.asarray(train)
    y=np.asarray(positive)
    e=np.asarray(edges)
    if i.dtype.kind not in 'iu' or y.dtype!=bool or i.ndim!=1 or i.shape!=y.shape or len(np.unique(i))!=len(i):
        raise ValueError('one role for each distinct training index')
    if e.ndim!=2 or e.shape[1] not in (2,3) or e.dtype.kind not in 'iu':
        raise ValueError('edge list')
    a,b=e[:,:2].T
    if any(((z<0)|(z>=n)).any() for z in (a,b,i)) or np.any(a==b):
        raise ValueError('row IDs')
    p=np.zeros(n,bool);p[i]=y
    exposed=np.zeros(n,bool)
    exposed[a[p[b]]]=True;exposed[b[p[a]]]=True
    return exposed


def compare(x,y,cx,cy,penalty=np.inf):
    """Realized pair credit vectors. Use the same fitted model for each pair."""
    base=_credit(x-y)
    favor=(~cx)&cy
    adverse=cx&(~cy)
    high=1. if np.isinf(penalty)else _credit((x+penalty)-y)
    low=0. if np.isinf(penalty)else _credit((x-penalty)-y)
    return np.stack((np.ones_like(base),base,.5+.5*favor-.5*adverse,
                     favor*(high-base),adverse*(base-low)),axis=-1)
