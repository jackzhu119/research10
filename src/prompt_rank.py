"""Exact assignment check for tied integer risk ranks, independently within cues.
The score is the number of quiet predictions disagreeing with the requested
side. People with known first-prompt errors are cases. Conditional exchangeability
is required. First opportunity only, one person one observation.
"""
from collections import Counter,defaultdict
from math import comb
import numpy as np


def distribution(counts,e):
    """Number of arrangements by 2U. Each of e errors occupies one observed rank."""
    n=sum(counts)
    if min(counts)<1 or not 0<=e<=n:raise ValueError('Invalid sizes')
    d=[Counter()for j in range(e+1)]
    d[0][0]=1
    r=0
    for size in counts:
        rank=2*r+size+1
        nxt=[Counter()for j in range(e+1)]
        for done,t in enumerate(d):
            if not t:continue
            for m in range(max(0,e-done-(n-r-size)),min(size,e-done)+1):
                z=nxt[done+m]
                paths=comb(size,m)
                for u,k in t.items():z[u+m*rank]+=paths*k
        d=nxt;r+=size
    y={k-e*(e+1):int(v)for k,v in d[e].items()}
    pairs=e*(n-e)
    assert min(y)>=0 and max(y)<=2*pairs
    assert sum(y.values())==comb(n,e)and sum(q*k for q,k in y.items())==pairs*comb(n,e)
    return y


def group_data(cue,error,score):
    c,e,s=map(np.asarray,(cue,error,score))
    if any(a.ndim!=1 or a.dtype.kind not in 'bui' for a in (c,e,s))or not c.shape==e.shape==s.shape:
        raise ValueError('Three aligned integer vectors required')
    if not len(c)or not np.isin(c,[0,1]).all()or not np.isin(e,[0,1]).all():
        raise ValueError('Binary actual first cue and binary observed errors needed')
    return [(e[c==j].astype(int),s[c==j])for j in np.unique(c)]


def exact_auc(cue,error,score):
    law={0:1}
    den=double=0
    for e,x in group_data(cue,error,score):
        pos=x[e==1];neg=x[e==0]
        double+=int(2*(pos[:,None]>neg).sum()+(pos[:,None]==neg).sum())
        den+=len(pos)*len(neg)
        count=np.unique(x,return_counts=True)[1].tolist()
        add=distribution(count,len(pos))
        z=defaultdict(int)
        for i,a in law.items():
            for j,b in add.items():z[i+j]+=a*b
        law=z
    if not den:raise ValueError('No pair with matched requested side and opposite outcomes')
    assert double in law
    total=sum(law.values())
    high=sum(k for q,k in law.items()if abs(q-den)>=abs(double-den))
    return dict(pairs=den,double=double,auc=double/(2*den),states=len(law),
                arrangements=total,two_sided=high,p=high/total)


def interval(cue,error,score,draws=10000,seed=684):
    rng=np.random.default_rng(seed)
    samples=np.zeros(draws);n=0
    for e,x in group_data(cue,error,score):
        sorted_ranks=np.unique(x,return_inverse=True)[1]
        def resample(v):
            freq=np.bincount(sorted_ranks[e==v],minlength=sorted_ranks.max()+1)
            return rng.multinomial(freq.sum(),freq/freq.sum(),draws)
        if min(e)==max(e):continue
        a=resample(1);b=resample(0)
        samples+=np.sum(a*(np.cumsum(b,axis=1)-.5*b),axis=1)
        n+=e.sum()*(len(x)-e.sum())
    if n==0:raise ValueError('No eligible pairs')
    return np.quantile(samples/n,[.025,.975])
