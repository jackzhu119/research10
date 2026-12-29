"""A label-access audit for flash spellers, with no neural signal input.
Rows are events, columns physical keys, one instructed key per command.

For a particular true key y let D(y,k) be the rows that distinguish it
from rival k. The rival survives if all of D are absent from training.
The union of the surviving D is exactly the set of test roles that
cannot be logically certified. It is a subset of the withheld rows.
The expected number of surviving rivals is sum_k q**len(D(y,k)).
All probabilities concern a specified information set, not utilization
by any particular model. Requires only NumPy.
"""
import numpy as np


def incidence(a):
    a=np.asarray(a)
    if a.ndim!=2 or a.shape[0]<1 or a.shape[1]<2 or not np.isin(a,[0,1]).all():
        raise ValueError('expected a binary rows by keys matrix')
    return a.astype(bool,copy=False)


def solve(a,observed,roles):
    """Return -1 (unknown), 0, or 1 per query, and the compatible keys.
    Supply only labels on the observed rows, in ascending row order.
    """
    a=incidence(a)
    v=np.asarray(observed)
    z=np.asarray(roles)
    if v.shape!=(len(a),)or v.dtype!=bool:raise ValueError('boolean row view')
    if z.shape!=(int(v.sum()),) or not np.isin(z,[0,1]).all():raise ValueError('training roles')
    keep=np.flatnonzero((a[v]==z[:,None]).all(0))
    out=np.full(len(a),-1,dtype=np.int8)
    if len(keep):
        b=a[:,keep]
        out[b.all(1)]=1
        out[~b.any(1)]=0
    return out,keep


def simple(a,observed,roles,partition):
    """Exact repeats and local one-positive quota as separate controls."""
    a=incidence(a)
    v=np.asarray(observed)
    w=np.asarray(roles)
    n=int(partition)
    if v.shape!=(len(a),)or v.dtype!=bool or w.shape!=(int(v.sum()),)or not np.isin(w,[0,1]).all():
        raise ValueError('incompatible training view')
    if n<2 or len(a)%n or not np.all(a.reshape(-1,n,a.shape[1]).sum(1)==1):
        raise ValueError('expected partitions of the keys')
    # Start with only known roles. Never fill a fold recursively.
    y=np.full(len(a),-1,np.int8);y[v]=w
    _,idx=np.unique(a,axis=0,return_inverse=True)
    ids=idx.ravel()
    lo=np.full(ids.max()+1,2,np.int8);hi=np.full_like(lo,-1)
    np.minimum.at(lo,ids[v],w.astype('i1'));np.maximum.at(hi,ids[v],w.astype('i1'))
    duplicate=np.where(lo==hi,hi,-1)[ids]
    z=y.reshape(-1,n)
    part=np.where((z==1).sum(1,keepdims=True)==1,0,
          np.where((z==0).sum(1,keepdims=True)==n-1,1,-1))
    local=np.where(z<0,part,z).ravel()
    return duplicate,local


def _subset(values,op,m):
    # Subset zeta transform for sum or set union.
    for j in range(m):
        width=1<<j
        z=values.reshape(-1,2,width)
        op(z[:,1],z[:,0],out=z[:,1])


def exact(a,q=.2):
    """Per-key analytic exposure probabilities under independent row hiding.

    The held-row rate is the ratio of expected counts, equivalently
    conditioning a uniformly chosen row to be hidden. Key statistics
    condition on at least one row held. Exact enumeration, floating arithmetic.
    Repeated masks are compressed. Limited to 20 different masks.
    """
    a=incidence(a)
    if not np.isfinite(q)or not 0<q<=1:raise ValueError('0 < q <= 1')
    b,counts=np.unique(a,axis=0,return_counts=True)
    m,k=b.shape
    if m>20 or k>65535:raise ValueError('use pair_risk for large arrays')
    weight=np.ones(1)
    number=np.zeros(1,np.int32)
    for c in counts:
        h=q**int(c)
        weight=np.r_[weight*(1.-h),weight*h]
        number=np.r_[number,number+c]
    if abs(weight.sum()-1)>2e-12:raise ArithmeticError('weight check')
    code=(np.uint32(1)<<np.arange(m,dtype=np.uint32))@b.astype(np.uint32)
    totals={}
    # Zero all-observed probability out of the key endpoint only.
    p_any=-np.expm1(len(a)*np.log1p(-q))if q<1 else 1.
    conditioned=weight.copy()
    conditioned[0]-=(1-q)**len(a)
    if conditioned[0]<-1e-13:raise ArithmeticError('conditioning')
    conditioned[0]=max(0.,conditioned[0])
    conditioned/=p_any
    duplicate_miss=float(counts@(q**(counts-1)))/len(a)
    for y in np.unique(code):
        d=code^y
        count=np.zeros(1<<m,np.uint16)
        union=np.zeros(1<<m,np.uint32)
        np.add.at(count,d,1)
        union[d]=d
        _subset(count,np.add,m)
        _subset(union,np.bitwise_or,m)
        miss=float((weight*number[union]).sum()/(len(a)*q))
        alt=float((weight*(count-1)).sum())
        loss=float((conditioned*((count-1).astype(float)/count)).sum())
        uncertain=float(conditioned[count>1].sum())
        bound=float(np.sum(q**number[d[d!=0]]))+float((d==0).sum()-1)
        if not np.isclose(bound,alt,rtol=1e-10,atol=1e-300):
            raise ArithmeticError('incompatible pair marginal')
        totals[y]=(1.-miss,miss,1.-loss,loss,1.-uncertain,uncertain,alt,bound,
                   1.-duplicate_miss,1./(d==0).sum())
    arr=np.array([totals[h]for h in code])
    names='forced unresolved key_credit key_error unique nonunique rivals pair_check same_mask ideal'.split()
    return dict(zip(names,arr.T))


def pair_risk(a,q=.2):
    """Expected surviving rivals and an upper bound on unforced roles.
    Works without exhaustive subsets, including long irregular codebooks.
    """
    a=incidence(a).astype(np.int64)
    if not np.isfinite(q)or not 0<q<=1:raise ValueError('probability')
    d=a.sum(0)
    h=d[:,None]+d[None,:]-2*(a.T@a)
    chance=q**h
    np.fill_diagonal(chance,0.)
    # Union bound over rival differences, conditional on a row being held.
    unresolved=np.minimum(1.,(h*chance).sum(1)/(len(a)*q))
    return dict(rivals=chance.sum(1),unresolved_upper=unresolved)


def quota(q,n):
    """One positive per n rows. Observed target forces all unobserved negatives."""
    return ((1-q)**(n-1)+(n-1)*(1-q))/n
