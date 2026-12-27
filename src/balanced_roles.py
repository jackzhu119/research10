"""Pre-acquisition assignment of target roles. No synthetic EEG.

One cycle of r x c consecutive h contains each pair once. On any
length L=lcm(r,c) segment beginning at a multiple of L, a solution to
the row/column congruences exists precisely for pairs with the correct
difference modulo gcd(r,c), and is unique within the segment. Different
segments exhaust those differences. Every segment is balanced for row
and column individually and a partial segment differs by at most one.

For q positive roles out of K equally exposed roles per packet, let f
denote the vector of positive counts in n packets. For any two roles,
the two directed counts of positive vs negative comparisons differ by
f_i - f_j. Sorting by f attains the maximum static AUC
  1/2 + sum_{i<j} |f_i-f_j| / (2 n q (K-q)).
Moving one count from a larger cell to a smaller cell when they differ
by at least two weakly decreases the sum of absolute differences: the
terms involving any third cell cannot increase and the pair strictly
improves. Apply within each family and also to the command cells.
The construction attains the resulting integer lower bounds together
at each prefix, including the maximum frequency of a single command.
For a uniform complete grid the event sum divided by n is |r-c|;
ranking separately within each family removes this geometric term.
"""
from math import gcd,lcm
import numpy as np


def integer(x):
    if isinstance(x,(bool,np.bool_))or not isinstance(x,(int,np.integer))or x<1:
        raise ValueError('positive integer')
    return int(x)


def _next(rows,cols,n):
    a=np.arange(n)
    return np.column_stack((a%rows,(a+a//lcm(rows,cols))%cols))


def direct(k,n,rng):
    """One stratum. Feed independent random draws for distinct strata."""
    k=integer(k);n=integer(n)
    if k<2:raise ValueError('choices')
    return rng.permutation(k)[np.arange(n)%k]


def grid(rows,cols,n,rng):
    """Assign 0-based requested cells before acquisition.

    A stratum is an agreed set of equivalent replications. Physical
    flash generation is independent of these draws. This allocates
    target roles, not an identity renaming after recording.
    """
    r=integer(rows);c=integer(cols)
    if min(r,c)<2:raise ValueError('at least two per family')
    h=_next(r,c,integer(n))
    return np.column_stack((rng.permutation(r)[h[:,0]],rng.permutation(c)[h[:,1]]))


def equal_counts(k,n):
    k=integer(k);n=integer(n)
    return np.full(k,n//k,int)+(np.arange(k)<n%k)


def risk(f,n,q=1):
    """Uniform role exposure, fixed positive count q, ranking held fixed across the pool."""
    n=integer(n);q=integer(q);f=np.asarray(f)
    if (f.ndim!=1 or f.dtype.kind not in 'iu' or len(f)<=q or
         (f<0).any()or (f>n).any()or int(f.sum())!=n*q):
        raise ValueError('positive counts')
    k=len(f)
    gap=int((2*np.arange(k)+1-k)@np.sort(f.astype(np.int64)))
    return .5+gap/(2*n*q*(k-q))


def command(f,n):
    a=risk(f,n)
    return dict(command_max_auc=a,command_retained=2*(1-a),max_top1=np.max(f)/n)


def evaluate(n,r,c,*,events=None):
    if events is None:
        row=equal_counts(r,n);col=equal_counts(c,n);f=equal_counts(r*c,n)
    else:
        x=np.asarray(events)
        if x.dtype.kind not in 'iu' or x.shape!=(n,2)or np.any(x<0)or np.any(x>=[r,c]):
            raise ValueError('one requested cell per replication')
        row=np.bincount(x[:,0],minlength=r)
        col=np.bincount(x[:,1],minlength=c)
        f=np.bincount(x[:,0]*c+x[:,1],minlength=r*c)
    a=risk(np.r_[row,col],n,2)
    u=risk(row,n);v=risk(col,n)
    return dict(event_max_auc=a,event_retained=2*(1-a),within_family_max_auc=(u+v)/2,
                row_max_auc=u,column_max_auc=v,**command(f,n))


def verify_prefix(rows,cols):
    r=integer(rows);c=integer(cols)
    if min(r,c)<2:raise ValueError('choices')
    steps=_next(r,c,2*r*c)
    nr=np.zeros(r,dtype=int);nc=np.zeros(c,dtype=int);cell=np.zeros(r*c,dtype=int)
    for i,(a,b) in enumerate(steps,1):
        nr[a]+=1;nc[b]+=1;cell[a*c+b]+=1
        if max(np.ptp(nr),np.ptp(nc),np.ptp(cell))>1:raise AssertionError('unbalanced prefix')
        if i%lcm(r,c)==0:
            if (np.ptp(nr)or np.ptp(nc)):raise AssertionError('incomplete family')
            if len(set((x-y)%gcd(r,c)for x,y in steps[i-lcm(r,c):i]))!=1:
                raise AssertionError('difference')
    return len(steps)
