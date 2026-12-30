"""Pre-fit flash leakage checks. No EEG, target or fitted parameter is read.

A command has K options with a known flash x key incidence matrix A.
One target is uniform on the K options. A visible training row reveals
the corresponding bit of its column. Given these bits, the posterior is
uniform on an equivalence class of keys sharing that observed pattern.
If u_i keys in this class light up at held row i, then

   # keys with (row i positive, j negative)
       - # keys with (row j positive, i negative) = u_i - u_j.

Thus the posterior count order is optimal SIMULTANEOUSLY for every
pair. Its expected twice-hits exceed the chance value by the sum of
absolute count differences across unordered held pairs in all classes.
The denominator is the sum of the number of real positive-negative
pairs over all key hypotheses. Give ties half credit. This is for pooled
pairs within a command and fold, conditional on the specified channel.
It is not a bound for EEG or for unequal target probabilities.
"""
import numpy as np
from scipy.stats import rankdata
from role_exposure import incidence


def subset(a,held):
    """Exact expectations and all-target scores in one command fold."""
    a=incidence(a)
    h=np.asarray(held)
    if h.shape!=(len(a),)or h.dtype!=bool or not h.any():
        raise ValueError('nonempty boolean test subset required')
    k=a.shape[1]
    m=int(h.sum())
    if h.all():
        group=np.zeros(k,dtype=int)
    else:
        code=np.packbits(a[~h].T,axis=1)
        group=np.unique(code,axis=0,return_inverse=True)[1].ravel()
    u=a[h].T.astype(np.int64)
    size=np.bincount(group)
    n=len(size)
    counts=np.zeros((n,m),dtype=np.int64)
    np.add.at(counts,group,u)
    always=counts==size[:,None]
    never=counts==0
    forced=(always|never).sum(1)[group]
    # Per-key terms make the diagnostic directly checkable with a known role vector.
    p=u.sum(1);pairs=p*(m-p)
    def twice(scores):
        r=rankdata(scores,axis=1,method='average')
        return ((r[group]*2).astype(np.int64)*u).sum(1)-p*(p+1)
    best=twice(counts)
    only=twice(always.astype(np.int8)-never.astype(np.int8))
    surplus=int((np.sort(counts,axis=1)*(2*np.arange(m)+1-m)).sum())
    if best.sum()!=pairs.sum()+surplus:raise ArithmeticError('rank identity')
    if not (pairs.sum()<=only.sum()<=best.sum()<=pairs.sum()*2):
        raise ArithmeticError('invalid optimum')
    # Number of held bits that a prior-independent decoder can certify
    # regardless of which training pattern comes into view.
    uniform_fixed=(always|never).all(0).sum()
    return dict(held=m,classes=n,probability_correct_key=n/k,
                fixed_rows=int(uniform_fixed),possible=(always|never).any(0).sum(),
                surplus=surplus,pairs=pairs,twice=best,twice_forced=only,
                forced=forced,unique_key=size[group]==1)


def audit(a,fold):
    """Expectations for an actual assignment. Keep all held slots including
    folds with zero positive-negative comparisons. Returns no guessed labels.
    """
    a=incidence(a);f=np.asarray(fold);n,k=a.shape
    if f.shape!=(n,)or f.dtype.kind not in 'uiU':raise ValueError('fold labels')
    ans={key:np.zeros(k,'i8')for key in ('pairs','twice','twice_forced','forced','unique_key')}
    fixed=possible=0
    keys_credit=0.
    for j in np.unique(f):
        z=subset(a,f==j)
        for field in ans:
            ans[field]+=z[field]*(z['held']if field=='unique_key'else 1)
        keys_credit+=z['held']*z['probability_correct_key']
        fixed+=z['fixed_rows'];possible+=z['possible']
    den=int(ans['pairs'].sum())
    return dict(n=n,k=k,compared=den/k,keys_without_pairs=int((ans['pairs']==0).sum()),
       forced=ans['forced'].mean()/n,guaranteed=fixed/n,possible=possible/n,
       forced_min=ans['forced'].min()/n,forced_max=ans['forced'].max()/n,
       unique=ans['unique_key'].mean()/n,key_credit=keys_credit/n,
       optimum=None if not den else ans['twice'].sum()/(2*den),
       only_forced=None if not den else ans['twice_forced'].sum()/(2*den)),ans
