"""Finite schedule checks when three previous command packets are visible.

A rotation is not a fresh draw. The key oracle sees only the three previous
true keys and knows the inventory (and, in a rotation, the full cyclic order).
Its limits require future assignments independent of other observed data
given those previous keys. They do not cover a longer stateful history.
"""
import numpy as np
from collections import Counter,defaultdict
from cyclic_history import ranks,lookup,validate,split_max


def window_input(raw,y,table):
    u=validate(raw,2);t=np.asarray(y);p=lookup(table)
    n,k=u.shape
    if (n<4 or t.shape!=(n,) or t.dtype.kind not in 'iu'
            or t.max()>=k or t.min()<0 or p.shape[1]!=k):
        raise ValueError('At least four commands, valid keys and aligned evidence required')
    return u,t.astype(int),p


def cyclic_ceiling(y):
    d=defaultdict(Counter)
    for j,t in enumerate(y):
        d[tuple(y[i]for i in (j-3,j-2,j-1))][t]+=1
    return sum(max(q.values())for q in d.values())/len(y)


def distinct(n,batch=12):
    # Different physical indices are required, not different labels.
    for i in range(0,n,batch):
        a,b,c=np.mgrid[i:min(i+batch,n),:n,:n]
        ix=(a!=b)&(a!=c)&(b!=c)
        yield a[ix],b[ix],c[ix]


def fresh(raw,keys,table):
    """Exact expectation over all without-replacement schedules, no RNG."""
    x,y,p=window_input(raw,keys,table)
    n,k=x.shape
    mass=np.bincount(y,minlength=k)
    post=np.bincount(y[3:],minlength=k)
    assert post.sum()==n-3
    byphase=ranks(x)@p.T
    a,b,c=[np.roll(byphase,j,1)for j in [3,2,1]]
    def predict(i,j,l):
        value=a[i]+b[j]+c[l]
        return split_max(split_max(value)@p)
    z=np.arange(n)
    cy=predict(z-3,z-2,z-1)
    rv=cy[z,y]
    high=cyclic_ceiling(y)
    prior_total=0.;score=0.;partial=0.;m=0
    for i,j,l in distinct(n):
        out=predict(i,j,l)
        t=np.arange(len(i))
        before=np.broadcast_to(mass,out.shape).copy()
        region=out@post
        for a0 in (i,j,l):
            before[t,y[a0]]-=1
            region-=out[t,y[a0]]*(a0>=3)
        assert before.min()>=0
        prior_total+=before.max(1).sum()
        score+=np.einsum('ij,ij->',out,before)
        partial+=region.sum()
        m+=len(i)
    assert m==n*(n-1)*(n-2)
    den=m*(n-3)
    exact=score/den;best=prior_total/den
    if exact>best+1.e-11:raise ArithmeticError("Exceeded the finite-population bound")
    return dict(records=n,triples=m,ordered_queries=den,cyclic_oracle=high,
          mode=mass.max()/n,orientations=rv.mean(),recorded=rv[3:].mean(),
          fresh=exact,oracle=best,conditional=partial/((n-3)*(n-1)*(n-2)*(n-3)),
          eeg=split_max(x)[z,y].mean(),eeg_matched=split_max(x)[z,y][3:].mean())
