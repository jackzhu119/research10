"""Exact policy sensitivity of top-one accuracy when a best score is tied.

Supply the binary maximizing set for every query, with corresponding
zero-based target labels FOR EVALUATION ONLY. For a globally fixed uniform
candidate priority, each nonempty set has a uniform winner. Splitting
credit is exact in expectation. Outcomes on different queries need not
be independent. This module does not infer human intentions or fit a policy.
"""
import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
import numpy as np


def clean(winners,labels):
    w=np.asarray(winners)
    y=np.asarray(labels)
    if (w.ndim!=2 or min(w.shape)<1 or w.dtype.kind not in 'biuf' or
            not np.isin(w,[0,1]).all()or not w.any(1).all()):
        raise ValueError('one nonempty binary maximizing set per command')
    if (y.shape!=(len(w),)or y.dtype.kind not in 'iu'or y.min()<0 or y.max()>=w.shape[1]):
        raise ValueError('one valid zero-based target per command')
    return w.astype(bool),y.astype(int)


def credits(winners,labels):
    w,y=clean(winners,labels)
    row=np.arange(len(w))
    return dict(fractional=w[row,y]/w.sum(1),first=(w.argmax(1)==y).astype(float),
                last=(w.shape[1]-1-w[:,::-1].argmax(1)==y).astype(float))


def sufficient(winners,labels):
    w,y=clean(winners,labels)
    m=w.sum(1)
    valid=w[np.arange(len(w)),y]
    variable=valid&(m>1)
    a=Counter()
    for c,r in zip(y[variable],w[variable]):
        a[frozenset(int(j)for j in np.flatnonzero(r)),int(c)]+=1
    return int(sum((m==1)&valid)),a


def probability(A,i,B,j):
    """Joint probability of two wins under a SINGLE common priority.
    If i=j it must be first on the union. Otherwise the first element of
    the union must be i outside B or j outside A. The other win is then
    uniform on its unaffected set. No other element can appear first.
    """
    u=len(A|B)
    if i==j:return Fraction(1,u)
    return (Fraction(int(i not in B),len(B))+Fraction(int(j not in A),len(A)))/u


def moments(winners,labels):
    """Exact mean and variances, in units of numbers correct."""
    constant,c=sufficient(winners,labels)
    mean=Fraction(constant);ind=Fraction(0);common=Fraction(0)
    events=list(c.items())
    for t,((A,i),k)in enumerate(events):
        p=Fraction(1,len(A))
        mean+=k*p
        ind+=k*p*(1-p)
        common+=k*k*p*(1-p)
        for (B,j),l in events[:t]:
            if not A.isdisjoint(B):
                common+=2*k*l*(probability(A,i,B,j)-p/len(B))
    assert common>=0
    return mean,ind,common


def distribution(winners,labels):
    """Exact frequencies for disjoint/identical relevant sets.
    Deterministic losses are ignored. The denominator is sum(values()).
    For overlapping relevant sets return None, not an independence product.
    """
    constant,c=sufficient(winners,labels)
    sets={a for a,_ in c}
    if len(set().union(*sets))!=sum(map(len,sets)):return None
    tally=Counter({constant:1})
    for a in sorted(sets,key=min):
        t=Counter()
        for z,n in tally.items():
            for j in a:t[z+c[a,j]]+=n
        tally=t
    return dict(sorted(tally.items()))


def sharp(winners,labels,max_symbols=18):
    """Sharp min, max counts for arbitrary overlapping sets (small active alphabet).

    Only candidates correct on at least one variable query can contribute.
    Put all inactive IDs last for maximization or first for minimization.
    For each possible first ID j among remaining IDs S, count its wins in
    all still-undecided sets contained in S by a subset sum transform.
    Those wins are added to the optimal value for S minus j.
    """
    w,y=clean(winners,labels)
    hist=distribution(w,y)
    if hist is not None:return min(hist),max(hist)
    constant,c=sufficient(w,y)
    active=sorted({i for _,i in c})
    n=len(active)
    if n>max_symbols:raise ValueError('too many active targets for subset enumeration')
    index={v:k for k,v in enumerate(active)}
    mask=(1<<n)-1
    def bound(largest):
        a=np.zeros((n,mask+1),np.int64)
        for (A,j),k in c.items():
            if not largest and any(v not in index for v in A):continue
            subset=sum(1<<index[v] for v in A if v in index)
            a[index[j],subset]+=k
        for j in range(n):
            u=a.reshape(n,-1,2,1<<j)
            u[:,:,1]+=u[:,:,0]
        opt=max if largest else min
        d=[0]*(mask+1)
        for s in range(1,mask+1):
            best=0 if largest else len(y)+1
            t=s
            while t:
                e=t&-t;t-=e
                best=opt(best,d[s-e]+int(a[e.bit_length()-1,s]))
            d[s]=best
        return constant+d[mask]
    return bound(False),bound(True)


def audit(winners,labels):
    w,y=clean(winners,labels)
    n,k=w.shape
    m,ind,fixed=moments(w,y)
    tied=w.sum(1)>1
    hist=distribution(w,y)
    possible=len(set(y[tied&w[np.arange(n),y]]))
    lo,hi=sharp(w,y)if hist is not None or possible<=18 else (None,None)
    return dict(commands=n,options=k,tied=int(tied.sum()),winning_target_tied=int(sum(tied&w[np.arange(n),y])),
           **{a:float(b.mean())for a,b in credits(w,y).items()},
           expected_correct=str(m),variance_independent_correct=str(ind),
           variance_shared_correct=str(fixed),min_fixed_correct=lo,max_fixed_correct=hi,
           distribution_fixed=hist)


if __name__=='__main__':
    p=argparse.ArgumentParser(description='Exact audit of fixed first-index dependence')
    p.add_argument('input',type=Path,help='NPZ containing winners (N,K) and labels (N,)')
    a=p.parse_args()
    with np.load(a.input,allow_pickle=False)as f:
        print(json.dumps(audit(f['winners'],f['labels']),indent=2))
