"""Expected fold-mean AUC of a controlled count-prior log-odds update.

A session has C complete repetitions of n roles with k positive in each.
Scores and true roles are FIXED before an exchangeable stratified assignment.
A held fold contains p positives and q negatives. A uniformly evaluated held
case-control pair is uniform over original pairs. Its probability of being in
the same repetition is 1/C, then any common prior shift cancels. Otherwise
condition on the positive from A and negative from B. Their remaining class
totals are A=(1+a,b), B=(c,1+d). Class draws are independent hypergeometrics
without replacement within each class. The score difference changes by

    log((1+a)(1+d)/(b*c))

or becomes a certain win if b*c=0. Mix this discrete law with the empirical
pair comparison curve, then average the fold AUCs equally. A forecast for a
fixed EEG ledger requires true class labels to evaluate that curve. No
calibration, retraining or inference about an actual deployment is implied.
"""
from fractions import Fraction
from functools import lru_cache
from collections import Counter
import math
import numpy as np
from stratified_risk import picks,falling


@lru_cache(None)
def fold_law(C,n,k,p,q):
    if any(type(t)!=int for t in (C,n,k,p,q))or not (C>=2 and 0<k<n<=64):
        raise ValueError('Invalid repetition design')
    P=k*C;M=(n-k)*C
    if not 1<=p<=P or not 1<=q<=M:raise ValueError('Both roles required in each fold')
    pos,a0=picks(P-1,p-1,k-1,k)
    neg,b0=picks(M-1,q-1,n-k,n-k-1)
    assert sum(w for i,j,w in pos)==a0 and sum(w for i,j,w in neg)==b0
    bins=Counter()
    for a,c,u in pos:
        for b,d,v in neg:
            bins[Fraction((1+a)*(1+d),b*c)if b*c else None]+=u*v
    assert sum(bins.values())==a0*b0
    law=tuple((f,Fraction(count,a0*b0))for f,count in bins.items())
    plus=Fraction(falling(M-q,n-k),falling(M,n-k))
    minus=Fraction(falling(P-p,k),falling(P,k))
    return law,plus,minus


def fold_sizes(C,n,k,folds=5):
    """Round-robin allocation used for class stratification, in multiset form.

    Swapping which class is first only rotates the fold-size multiset.
    """
    if (any(type(t)!=int for t in (C,n,k,folds))or not 0<k<n<=64 or C<2 or
          folds<2 or min(C*k,C*(n-k))<folds):
        raise ValueError('Every test fold needs positive and negative observations')
    return tuple((len(range(i,C*k,folds)),len(range((i-C*k)%folds,C*(n-k),folds)))for i in range(folds))


@lru_cache(None)
def session_law(C,n,k,folds=5):
    masses=Counter()
    certain=Fraction(0)
    for (p,q),copies in Counter(fold_sizes(C,n,k,folds)).items():
        law,plus,minus=fold_law(C,n,k,p,q)
        for ratio,mass in law:masses[ratio]+=mass*Fraction(copies,folds)
        certain+=copies*(p*plus+q*minus)/(C*n)
    assert sum(masses.values())==1
    return tuple(masses.items()),certain


def curve(y,x,n,k):
    t=np.asarray(y);v=np.asarray(x,dtype=float)
    if (type(n)!=int or type(k)!=int or not 0<k<n<=64 or t.ndim!=1 or v.shape!=t.shape or
        len(t)%n or len(t)<2*n or not np.isin(t,[0,1]).all()or not np.isfinite(v).all()or
        not (t.reshape(-1,n).sum(1)==k).all()):
        raise ValueError('Need finite aligned scores and binary roles in complete chronological repetitions')
    C=len(t)//n
    p=v[t==1]
    q=v[t==0]
    other=np.sort(q)
    den=len(p)*len(q)
    same=C*k*(n-k)
    neg=q.reshape(C,1,n-k)
    def credit(delta):
        u=p+delta
        all_pairs=np.searchsorted(other,u,side='left').sum(dtype=np.int64)+np.searchsorted(other,u,side='right').sum(dtype=np.int64)
        v=u.reshape(C,k,1)
        shared=2*int((v>neg).sum())+int((v==neg).sum())
        diff=int(all_pairs)-shared
        assert 0<=shared<=2*same and 0<=diff<=2*(den-same)
        return shared/(2*same),diff/(2*(den-same))
    return C,credit


def forecast(y,x,n,k,folds=5):
    C,comp=curve(y,x,n,k)
    law,force=session_law(C,n,k,folds)
    intra,cross=comp(0.)
    fixed=(intra+(C-1)*cross)/C
    quota=hard=updated=0.
    for ratio,prob in law:
        mass=float(prob)
        if ratio is None:
            quota+=mass
            hard+=mass
            updated+=mass
        else:
            quota+=mass*((ratio>1)+.5*(ratio==1))
            hard+=mass*cross
            if ratio==1:updated+=mass*cross
            else:updated+=mass*comp(math.log(float(ratio)))[1]
    def mix(x):return (intra+(C-1)*x)/C
    return dict(cycles=C,events=len(y),folds=folds,support=len(law),known_fraction=float(force),
           quota=(.5+(C-1)*quota)/C,raw=fixed,within=intra,hard=mix(hard),updated=mix(updated),
           gain=mix(updated)-fixed,ambiguous_increment=mix(updated)-mix(hard))


def update(x,r,s):
    """A controlled replacement of global prior log odds by residual log odds.
    A global offset is immaterial. ±infinity signifies a logically forced label.
    """
    x=np.asarray(x,float);p=np.asarray(r);q=np.asarray(s)
    if (p.shape!=x.shape or q.shape!=x.shape or x.ndim!=1 or not len(x)or
        p.dtype.kind not in 'iu'or q.dtype.kind not in 'iu'or not np.isfinite(x).all() or
        min(p.min(),q.min())<0 or np.any((p==0)&(q==0))):
        raise ValueError('Need finite scores and nonnegative residual role counts')
    a=np.where(p==0,-np.inf,np.inf)
    keep=(p>0)&(q>0)
    a[keep]=x[keep]+np.log(p[keep]/q[keep])
    return a
