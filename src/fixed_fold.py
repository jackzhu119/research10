"""Exact balanced-fold counterpart of the i.i.d. S658 transport law.

Each assignment block has characters * repeats * n items, randomly put
into equal folds. Condition on a designated positive and negative held
together. On that fold all remaining held slots are a simple random
sample from the remaining N-2. For a single held case condition on one
inclusion instead. Only one scalar per contrast is exported.
"""
from math import comb
from fractions import Fraction
from functools import lru_cache


def choose(n,k):
    return comb(n,k)if 0<=k<=n else 0


def counts(n,k,pos):
    for i in range(k-pos+1):
        for j in range(n-k-1+pos+1):
            yield i+j, Fraction(i+pos,i+j+1),comb(k-pos,i)*comb(n-k-1+pos,j)


@lru_cache(None)
def balanced(n,k,repeats,characters,folds=5):
    values=[n,k,repeats,characters,folds]
    if any(not isinstance(t,int)or isinstance(t,bool)or t<1 for t in values)or not (
          1<=k<n<=64 and folds>=2 and repeats>=2):
        raise ValueError("At least two cycles and two folds, positive dimensions with 0 < k < n <= 64")
    N=n*repeats*characters
    h,r=divmod(N,folds)
    if r or h<2:raise ValueError("Need equally sized test folds, at least two items per fold")
    ways=choose(N-2,h-2)
    outside=[choose(N-2*n,h-2-t)for t in range(2*n-1)]
    twice=total=0
    for i,p,w in counts(n,k,1):
        for j,q,v in counts(n,k,0):
            a=w*v*outside[i+j]
            twice+=a*(2*int(p>q)+int(p==q));total+=a
    assert total==ways
    between=Fraction(twice,2*ways)
    def absent(t,m):
        return Fraction(choose(N-t-m,h-t),choose(N-t,h-t))
    frac=(k*absent(1,n-k)+(n-k)*absent(1,k))/n
    force=absent(2,n-k)+absent(2,k)-absent(2,n)
    full=(Fraction(1,2)+(repeats-1)*between)/repeats
    return dict(n=n,k=k,repeats=repeats,characters=characters,folds=folds,total=N,test=h,
        between_auc=float(between),within_auc=.5,command_auc=float(full),
        fraction_forced=float(frac),cross_loss_fraction=float(force),
        command_force_only_auc=float(Fraction(1,2)+force*(repeats-1)/(2*repeats)))
