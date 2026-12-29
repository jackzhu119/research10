"""What flash AUC can certify about a complete sum or rank-sum choice.

The layout B has F rows and K options of equal exposure P. The response
ranking is oriented so larger means more positive. Let D(y) count negative
scores exceeding positive ones plus half the ties. AUC = 1-D/(P(F-P)).
Computing D(y) for every hypothetical option requires no answer key.
Minimizing D is exactly maximizing the sum of within-command midranks.

For options y,c with P-m common slots, delete the shared positives.
There are m exclusive positives and m exclusive negatives. Among the m*m
exclusive pairs, the two hypotheses pay complementary costs, including
half cost per tie. Therefore D(y)+D(c) >= m*m. A rank-sum rival can tie or
beat y only if D(y) >= m*m/2. Equal scores on all exclusive positions, with
the common positives above and the other negatives below, attain equality
for both. No decoder given only these scores and the layout can guarantee
either option as a unique correct decision at that boundary for both truths.

For ordinary sums: sort each exclusive set ascending. If one rival order
statistic strictly exceeds its counterpart at index j (1-based), at least
j*(m-j+1) >= m pairs are strictly inverted. Otherwise a tie in sums forces
the sorted sets to agree pointwise and costs m*m/2. Thus the loss required
for a non-unique or wrong raw-sum decision is min(m,m*m/2). A high outlier
in a single rival-only slot attains m for strict error. For m=0 the options
are aliases and the universal radius is zero. Bounds assume real sums,
never the numerical tie tolerance of a particular implementation.

Only a per-command AUC relative to a given truth can certify correctness.
A dataset mean cannot replace it. This is a scoring audit on completed
commands, not a real-time confidence score or an estimate of patient benefit.
"""
from functools import lru_cache
import numpy as np
from scipy.stats import rankdata


def template(layout):
    a=np.asarray(layout)
    if a.ndim!=2 or min(a.shape)<2 or a.dtype.kind not in 'iubf' or not np.isin(a,[0,1]).all():
        raise ValueError('Expected finite binary slots by alternatives')
    return a.astype(np.int64)


def _vector(scores,n):
    x=np.asarray(scores)
    if x.ndim not in (1,2)or x.shape[-1]!=n or not x.size or x.dtype.kind not in 'iuf' or not np.isfinite(x).all():
        raise ValueError('Expected one or more rows of finite real scores')
    if x.dtype.kind in 'iu' and (np.max(x)>2**53 or np.min(x)<-(2**53)):
        raise ValueError('Input cannot be safely ranked as binary64')
    return x.astype(float)


def geometry(layout):
    a=template(layout)
    n=a.sum(0)
    p=int(n[0])
    if np.ptp(n)or p<1 or p==len(a):raise ValueError('Require equal and nontrivial exposure')
    missing=p-a.T@a
    np.fill_diagonal(missing,p+1)
    m=missing.min(1)
    return p,m,np.minimum(m*m,2*m),m*m


def score(layout,scores):
    """Return candidate-wise twice-inversion counts and pre-outcome radii."""
    a=template(layout)
    x=_vector(scores,len(a))
    p,m,sbound,rbound=geometry(a)
    r2=np.rint(2*rankdata(x,axis=-1)).astype(np.int64)
    loss2=p*(2*len(a)-p+1)-r2@a
    auc=1-loss2/(2*p*(len(a)-p))
    raw=x@a
    if not np.isfinite(raw).all():raise ValueError('Non-finite sum')
    return dict(raw=raw,rank=-loss2,auc=auc,loss2=loss2,m=m,
        bound_sum=sbound,bound_rank=rbound)


def witness(layout,y,rival,mode):
    """Construct the strict-sum or ambiguous-rank example, for testing only."""
    a=template(layout)
    geometry(a)
    if not (0<=y<a.shape[1]and 0<=rival<a.shape[1]and y!=rival):raise ValueError('Distinct options required')
    v=a[:,y].astype(bool);b=a[:,rival].astype(bool)
    m=int((v&~b).sum())
    s=np.full(len(a),-1.,float)
    s[v&b]=m+2.
    s[v^b]=0.
    if mode=='sum':
        if not m:raise ValueError('Identical columns cannot be strictly ordered')
        s[v&~b]=1.
        s[np.flatnonzero(b&~v)[0]]=m+1.
    elif mode!='rank':raise ValueError('Unknown witness')
    return s


@lru_cache(maxsize=512)
def _gram_rank(n,b):
    """Exact fraction-free elimination of the small positive semidefinite Gramian."""
    g=np.frombuffer(b,dtype=np.int64).reshape(n,n).tolist()
    den=1
    for i in range(n):
        j=next((k for k in range(i,n)if g[k][k]!=0),None)
        if j is None:return i
        if i!=j:
            g[i],g[j]=g[j],g[i]
            for a in g:a[i],a[j]=a[j],a[i]
        pivot=g[i][i]
        if pivot<=0:raise ArithmeticError('Expected a positive pivot')
        for j in range(i+1,n):
            for k in range(i+1,n):
                a,r=divmod(g[j][k]*pivot-g[j][i]*g[i][k],den)
                if r:raise ArithmeticError('Nonintegral elimination')
                g[j][k]=a
        den=pivot
    return n


@lru_cache(maxsize=128)
def _basis(rows,k,data):
    a=np.frombuffer(data,dtype=np.uint8).reshape(rows,k).astype(np.int64)
    inc=a[:,1:]-a[:,[0]]
    g=inc.T@inc
    rank=_gram_rank(len(g),g.tobytes())
    u,e,_=np.linalg.svd(inc.astype(float),full_matrices=False)
    if rank!=int(np.sum(e>e.max()*max(inc.shape)*np.finfo(float).eps)):
        raise ArithmeticError('Numerical and integer ranks differ')
    return u[:,:rank]


def split(layout,scores):
    """Minimum-norm score vector preserving all command vote differences.

    The residual contributes the same number of points to every option.
    No training examples, label, distribution or EEG model needed.
    """
    a=template(layout)
    x=_vector(scores,len(a))
    q=_basis(*a.shape,a.astype(np.uint8).tobytes())
    v=(x@q)@q.T
    residual=x-v
    if not np.isfinite(residual).all():raise ValueError('Non-finite projection')
    return v,residual,q.shape[1]
