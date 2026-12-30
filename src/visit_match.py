"""Factorial visit matching for an existing score model. No model selection.
Entry i,j,t,s is performance for recipient i at visit t with the baseline
of donor j at visit s. For F the average with t=s and B with t!=s,
D(F)=D(B)+D(F-B), where D is mean diagonal minus mean off-diagonal.
D(B) measures cross-visit owner matching. D(F-B) subtracts generic visit
effects observed for the other donors. These are statistical interactions,
not causal isolations of stable physiology or day state.
"""
import numpy as np


def crossed(table):
    z=np.asarray(table,float)
    if z.ndim!=4 or min(z.shape)<2 or z.shape[0]!=z.shape[1]or z.shape[2]!=z.shape[3]or not np.isfinite(z).all():
        raise ValueError('Square recipient by donor by visit by visit tensor required')
    v=z.shape[-1]
    same=np.eye(v,dtype=bool)
    f=z[:,:,same].mean(-1)
    b=z[:,:,~same].mean(-1)
    return dict(matched=f,other_visit=b,extra=f-b)


def levels(x):
    a=np.asarray(x,float)
    if a.ndim!=2 or len(a)<2 or a.shape[1]!=len(a)or not np.isfinite(a).all():
        raise ValueError('Finite square matrix required')
    own=np.trace(a)/len(a)
    other=a[~np.eye(len(a),dtype=bool)].mean()
    return dict(own=own,peer=other,effect=own-other)


def weights(n,seed,draws=10000,permutations=49999):
    if n<2:raise ValueError('At least two participants')
    r=np.random.default_rng(seed)
    m=r.multinomial(n,np.full(n,1/n),draws)
    ok=(m*m).sum(1)<n*n
    # A draw containing a single identity has no defined comparator.
    # This is irrelevant at the study sizes, but guard small tests.
    if not np.any(ok):raise ValueError('No off-diagonal pairs in sample')
    p=r.permuted(np.broadcast_to(np.arange(n),(permutations,n)),axis=1)
    return m[ok],p


def estimate(a,draws,assign):
    u=levels(a)
    n=len(a)
    a=np.asarray(a,float)
    if draws.shape[1]!=n or assign.shape[1]!=n:
        raise ValueError('Participant count mismatch')
    diag=draws@a.diagonal()/n
    off=a.copy()
    np.fill_diagonal(off,0.)
    # Multiplicity weights on both axes. Two copies of the same
    # participant cannot be distinct donors.
    peer=((draws@off)*draws).sum(1)/(n*n-(draws*draws).sum(1))
    lo,hi=np.quantile(diag-peer,[.025,.975])
    pm=a[np.arange(n),assign].mean(axis=1)
    null=(pm-a.mean())*n/(n-1)
    p=(1+np.sum(abs(null)>=abs(u['effect'])-1.e-13))/(len(pm)+1)
    return dict(**u,lo=lo,hi=hi,p=p,permutations=len(pm),resamples=len(draws))
