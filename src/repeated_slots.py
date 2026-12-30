"""Finite-sample design audit when a physical flash repeats with a fixed role.

No score here is an estimate of what an EEG-only program will learn. Each
test key is (block ID, slot ID). Use IDs stripped of target/status bits.
"""
from fractions import Fraction
from math import comb
import numpy as np


def included(total,held,m):
    """Probability that m specified items are all held under simple sampling."""
    if m>held:return Fraction(0)
    return Fraction(comb(held,m),comb(total,m))


def expected(blocks,repeats,n,k,positives,negatives,scheme):
    """Exact expected key coverage and fold AUROC for one test fold.

    Assume complete balanced blocks of R rounds with one instance of each of
    n physical slots in every round and constant binary role within a key.
    Under 'event' uniformly sample each class separately and independently.
    Under 'round' sample whole rounds uniformly. Under 'block' sample blocks.
    Class counts must be numbers of held flashes, not rounds.

    Known positives outrank all negatives and held-out keys have score k/n.
    AUROC = 1 - .5 * u_pos*u_neg for uncovered test fractions u. Independent
    class shuffling permits the product of means. For whole rounds these
    fractions coincide at R*U/h for h test rounds and U wholly held blocks.
    E[U^2] = B p_R + B(B-1) p_2R using the two factorial moments. Squaring
    only the mean is generally biased for whole rounds.
    """
    values=(blocks,repeats,n,k,positives,negatives)
    if (any(type(v)!=int for v in values)or min(values)<1 or k>=n or n>64
            or scheme not in ('event','round','block')):
        raise ValueError('Need positive dimensions, both roles and a valid scheme')
    B=blocks;R=repeats
    P=B*R*k;N=B*R*(n-k)
    p=positives;m=negatives
    if p>P or m>N or p+m>=P+N:raise ValueError('Invalid split sizes')
    if scheme=='event':
        a=included(P-1,p-1,R-1)
        b=included(N-1,m-1,R-1)
        missing=Fraction(p*a+m*b,p+m)
        joint=a*b
    else:
        if p%k or m%(n-k)or p//k!=m//(n-k):raise ValueError('Need intact rounds')
        h=p//k
        if scheme=='block':
            if h%R:raise ValueError('Need intact blocks')
            missing=joint=Fraction(1)
        else:
            z=B*included(B*R,h,R)
            w=B*(B-1)*included(B*R,h,2*R)
            missing=Fraction(R,h)*z
            joint=Fraction(R*R,h*h)*(z+w)
    assert 0<=joint<=1 and 0<=missing<=1
    return 1-missing,1-joint/2


def codes(values):
    """Compact integer encoding for one column of public identifiers."""
    v=np.asarray(values)
    if v.ndim!=1 or not len(v)or v.dtype.kind not in 'iuU':raise ValueError('Provide nonempty integer or string keys')
    return np.unique(v,return_inverse=True)[1].astype(np.int64)


def keys(block,slot):
    a=codes(block);b=codes(slot)
    if a.shape!=b.shape:raise ValueError('Key length mismatch')
    return a*(1+b.max())+b


def lookup(masked,key,n,k):
    """Only binary training roles and -1 on every test row enter this call.

    Return numerator, denominator and the actual number of training examples
    per held key. Use design prior for unseen keys, even if test composition
    would allow a better guess. Training rows are not returned.
    """
    z=np.asarray(masked);u=codes(key)
    if (type(n)!=int or type(k)!=int or not 0<k<n<=64 or z.shape!=u.shape or
         z.dtype.kind!='i'or not np.isin(z,[-1,0,1]).all()):
        raise ValueError('Use aligned training roles with -1 on all held rows')
    test=z==-1
    if not test.any()or test.all():raise ValueError('Need training and assessment rows')
    length=int(u.max())+1
    count=np.bincount(u[~test],minlength=length)[u[test]]
    hits=np.bincount(u[z==1],minlength=length)[u[test]]
    return np.where(count,hits,k),np.where(count,count,n),count


def order(num,den):
    """Consecutive integer bins ordered by exact rational prior."""
    a=np.asarray(num);b=np.asarray(den)
    if (a.ndim!=1 or not len(a)or b.shape!=a.shape or a.dtype.kind not in 'iu'
       or b.dtype.kind not in 'iu'or (b<1).any()or(a<0).any()or (a>b).any()):
        raise ValueError('Invalid numerator/denominator pair')
    vals,idx=np.unique(np.stack((a,b),axis=1),axis=0,return_inverse=True)
    fractions=[Fraction(int(u),int(v))for u,v in vals]
    bins={v:i for i,v in enumerate(sorted(set(fractions)))}
    return np.array([bins[v]for v in fractions],int)[idx.reshape(-1)]


def combined(bins,eeg):
    """Order by audit prior, then within each bin by EEG. Preserve all ties."""
    x=np.asarray(bins);y=np.asarray(eeg)
    if (x.ndim!=1 or not len(x) or x.shape!=y.shape or x.dtype.kind not in 'iu'
            or y.dtype.kind not in 'fiu'or not np.isfinite(y).all()):
        raise ValueError('Use aligned integer bins and finite scores')
    ids=np.lexsort((y,x));z=np.empty(len(ids),int)
    z[ids]=np.cumsum(np.r_[True,(np.diff(x[ids])!=0)|(np.diff(y[ids])!=0)])
    return z
