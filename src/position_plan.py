"""S651. Design future cue lists before collecting data.

Minimize the number correct for the best position-only lookup, first among
all permutations preserving each row's multiset, then among those that also
minimize empirical position information and repeated pairs. Emit the latter
by default. A word is one indivisible item if presented as a vector.

This is an in-sample design statistic. It is no guarantee against knowledge
of a person's quota, peers, observed history or a cue-dependent display.
Separate training and evaluation groups before balancing. Do not reorder EEG.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from counter_schedule import encode,hist,plan,observed


def split(d,r,equalize):
    """Return a feasible integer subtable for the r high-capacity slots.

    d[i,j] counts person i's required copies of item j. Choose r units
    from every row, taking between lo[j] and hi[j] copies of each item.
    A saturated sink forces every direct lower-bound edge to be full.
    """
    n,k=d.shape
    L=int(d[0].sum())
    if r<0 or r>L:raise ValueError('Invalid number of high columns')
    c=d.sum(0)
    q,b=np.divmod(c,L)
    a=int(q.max())
    if equalize:
        lo=r*q+np.maximum(0,b-(L-r))
        hi=r*q+np.minimum(b,r)
        lo[q==a]=r*a+b[q==a]
    else:
        lo=np.maximum(0,c-(L-r)*a)
        hi=np.minimum(c,r*(a+1))
    if (lo>hi).any()or lo.sum()>n*r or hi.sum()<n*r:return None
    if r==0:return np.zeros_like(d)
    if r==L:return d.copy()
    if d.sum()>=2**31:raise ValueError('Flow capacity too large')
    src=n+k;extra=src+1;sink=src+2
    users=np.arange(n);items=n+np.arange(k)
    i,j=np.nonzero(d)
    srcs=np.r_[np.full(n,src),i,items,items,extra]
    ends=np.r_[users,n+j,np.full(k,sink),np.full(k,extra),sink]
    vals=np.r_[np.full(n,r),d[i,j],lo,hi-lo,n*r-lo.sum()]
    flow=csr_matrix((vals,(srcs,ends)),shape=(sink+1,sink+1),dtype=np.int64)
    flow.eliminate_zeros()
    ans=maximum_flow(flow,src,sink)
    if ans.flow_value!=n*r:return None
    y=ans.flow[:n,n:n+k].toarray().astype(np.int64)
    if not (np.all(y>=0)and np.all(y<=d)and np.all(y.sum(1)==r)
            and np.all(y.sum(0)>=lo)and np.all(y.sum(0)<=hi)):
        raise ArithmeticError('Flow verification failed')
    return y


def optimize(d,balanced):
    """Minimize B=sum_t max_j count(t,j). Let a=floor(max_j c_j/L).

    A candidate B=a*L+r needs only r columns of capacity a+1 and the
    remainder of capacity a. Indeed, pad any feasible peak vector to
    integer sum B. Its largest r components sum to at least r*(a+1)
    and the smallest r to at most this. Mixing the corresponding groups
    to attain exactly r*(a+1) gives a fractional feasible split. Flow
    integrality permits a whole split. Color each group equitably.
    If global label counts must be equitable, a label with q_j=a must
    place all b_j extras in the r high columns. All other labels fit.
    Increasing r merely relabels one of the low columns as high.
    """
    L=int(d[0].sum())
    a,b=divmod(int(d.sum(0).max()),L)
    left=max(b,L*(1-a))-1;right=L;best=d.copy()
    while right-left>1:
        r=(left+right)//2
        f=split(d,r,balanced)
        if f is None:left=r
        else:right=r;best=f
    return a*L+right,best


def counts(x):
    _,z=encode(x)
    return int(hist(z.T).max(1).sum())


def minimum(x):
    """The two minima are integers in units of correctly guessed items."""
    _,z=encode(x)
    d=hist(z)
    p=optimize(d,False)[0];q=optimize(d,True)[0]
    if not max(z.shape[1],d.sum(0).max())<=p<=q<=z.size:
        raise ArithmeticError('Inconsistent bounds')
    return dict(global_hits=p,balanced_hits=q,items=z.size)


def assign(x,seed=None,*,balanced=True):
    """Use the actual quotas. Only the balanced mode guarantees all objectives
    are attained subject to the additional equality-of-counts constraint."""
    x=np.asarray(x)
    labels,z=encode(x)
    n,L=z.shape
    rng=np.random.default_rng(seed)
    order=rng.permutation(n)
    d=hist(z[order])
    perm=rng.permutation(d.shape[1])
    d=d[:,perm]
    optimum,high=optimize(d,balanced)
    def part(v):
        size=int(v[0].sum())
        if size==0:return np.empty((n,0),dtype=int)
        m=np.stack([np.repeat(perm,row)for row in v])
        return plan(m,rng)
    joined=np.concatenate((part(high),part(d-high)),axis=1)
    out=joined[np.argsort(order)][:,rng.permutation(L)]
    if not np.array_equal(np.sort(out,axis=1),np.sort(z,axis=1)):
        raise ArithmeticError('Inventory mismatch')
    count=hist(out.T)
    if int(count.max(1).sum())!=optimum or (balanced and np.ptp(count,axis=0).max()>1):
        raise ArithmeticError('Allocation missed its certificate')
    return labels[out].reshape(x.shape)


def check_plan(x,y):
    """Validate any candidate equitable design against the two integer optima."""
    x=np.asarray(x);y=np.asarray(y)
    if x.shape!=y.shape:raise ValueError('Layout changed')
    n,L=x.shape[:2]
    for old,new in zip(x.reshape(n,L,-1),y.reshape(n,L,-1)):
        if sorted(map(tuple,old))!=sorted(map(tuple,new)):
            raise ValueError('Per-person inventory changed')
    cert=minimum(x)
    a=observed(x);b=observed(y)
    if b['max_range']>1 or cert['balanced_hits']!=counts(y):
        raise ValueError('Candidate is not an optimal balanced plan')
    result=dict(people=n,slots=L,**cert,original=a,balanced=b)
    if x.ndim==3:
        result.update(character_before=observed(x.reshape(n,-1)),character_after=observed(y.reshape(n,-1)))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path,help='Local NPZ with items only')
    p.add_argument('--out',type=Path,help='Create a private local plan. Never overwrites')
    p.add_argument('--seed',type=int,help='Only for reproducible demonstrations')
    a=p.parse_args()
    with np.load(a.file,allow_pickle=False)as q:
        if q.files!=['items']:raise ValueError('Expected only items')
        x=q['items']
    y=assign(x,a.seed)
    ans=check_plan(x,y)
    if a.out:
        with a.out.open('xb')as f:np.savez_compressed(f,items=y)
    print(json.dumps(ans,indent=2,allow_nan=False))


if __name__=='__main__':main()
