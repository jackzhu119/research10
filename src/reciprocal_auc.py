"""Reciprocal balancing for weighted within-set AUC.

Each comparison has one positive state i and one negative state j.
W[i,j] is the total weight of those comparisons. A static score f
contributes half plus sign(f[i]-f[j])/2. For a score to give exactly
one half for EVERY f, exchange any two adjacent strict ranks. Only
their mutual comparisons change. Thus W[i,j]=W[j,i] is necessary,
and summing in reverse pairs proves sufficiency, including ties.

Under nonnegative downweighting, each direction can keep at most
min(W[i,j],W[j,i]). This construction achieves all those bounds at
once. For total retained fraction R a static scorer can therefore
get at most 1-R/2. Attainment requires all positive residual edges
to point down a common ranking, equivalent to acyclicity.

A held-out *metric*, not a predictor. This does not ensure robustness
to a score that uses other fields or changes with the command.
"""
from fractions import Fraction
import numpy as np


def _square(w):
    a=np.asarray(w,dtype=float)
    if (a.ndim!=2 or a.shape[0]!=a.shape[1]or not np.isfinite(a).all()
        or (a<0).any()or not np.isfinite(a.sum())or not a.sum()>0):
        raise ValueError('nonnegative finite comparison weights with positive mass')
    return a


def fixed_auc(w,f):
    a=_square(w)
    x=np.asarray(f,dtype=float)
    if x.shape!=(len(a),)or not np.isfinite(x).all():raise ValueError('one finite score per state')
    return float((a*((x[:,None]>x[None,:])+.5*(x[:,None]==x[None,:]))).sum()/a.sum())


def reciprocal(w):
    a=_square(w)
    v=np.minimum(a,a.T)
    scale=np.divide(v,a,out=np.zeros_like(a),where=a>0)
    return v,scale,float(v.sum()/a.sum())


def certify(w):
    """A valid strict ranking attaining the bound, or None for a cycle."""
    a=_square(w)
    e=a>a.T
    deg=e.sum(0)
    stack=list(np.flatnonzero(deg==0))
    rank=np.zeros(len(a),int)
    k=len(a)
    while stack:
        v=stack.pop()
        rank[v]=k;k-=1
        for j in np.flatnonzero(e[v]):
            deg[j]-=1
            if deg[j]==0:stack.append(j)
    return None if k else rank


def best_rank(w):
    """Independent subset recursion over strict rankings, for small numbers of states."""
    w=_square(w)
    n=len(w)
    if n>16:raise ValueError('certificate or smaller alphabet required')
    # Choose the lowest state in each subset. Higher states take all incoming edges to it.
    size=1<<n
    dp=np.zeros(size)
    gain=np.zeros((size,n))
    for mask in range(1,size):
        bit=(mask&-mask);j=bit.bit_length()-1
        gain[mask]=gain[mask^bit]+w[j]
        free=mask
        while free:
            bit=free&-free;j=bit.bit_length()-1
            dp[mask]=max(dp[mask],dp[mask^bit]+gain[mask^bit,j])
            free^=bit
    return float((dp[-1]+.5*np.trace(w))/w.sum())


def counts(labels,states):
    b=np.asarray(labels);z=np.asarray(states)
    if b.ndim!=1 or z.shape!=b.shape or not np.isin(b,[0,1]).all()or z.dtype.kind not in 'iuU':
        raise ValueError('one integer or text state per binary observation')
    b=b.astype(bool)
    if not b.any()or b.all():raise ValueError('both labels required in each comparison set')
    return b,z


def design(packets):
    """Each packet has the same total weight. Preserve exact symmetries across unequal sizes."""
    v=[counts(y,x)for y,x,_ in packets]
    if not v:raise ValueError('empty experiment')
    types={x.dtype.kind=='U'for y,x in v}
    if len(types)>1:raise ValueError('incompatible alphabets')
    alphabet=np.unique(np.concatenate([s for y,s in v]))
    n=len(alphabet)
    # Sum integer matrices before converting unequal denominators to rational weights.
    slabs={}
    coords=[]
    for y,x in v:
        r=np.searchsorted(alphabet,x)
        pos=r[y];neg=r[~y];d=len(pos)*len(neg)
        coords.append((y,pos,neg,d))
        if d not in slabs:slabs[d]=np.zeros((n,n),np.int64)
        slabs[d]+=np.outer(np.bincount(pos,minlength=n),np.bincount(neg,minlength=n))
    if len(slabs)==1:
        key=next(iter(slabs))
        w=slabs[key]/key
    else:
        w=np.zeros((n,n))
        for i,j in zip(*np.nonzero(sum(slabs.values()))):
            w[i,j]=float(sum(Fraction(int(a[i,j]),d)for d,a in slabs.items()))
    return alphabet,w,coords


def audit(packets,*,solve=False):
    """Packets are (binary_labels, nuisance_states, {name: frozen_score_vector}).

    raw and balanced are mappings from model name to AUC. A balanced
    entry is None if there is no reciprocal support. Matrix and scale
    are available for reuse with the alphabet in the returned order.
    """
    packets=list(packets)
    alphabet,w,coords=design(packets)
    v,scale,R=reciprocal(w)
    rank=certify(w)
    cap=1-R/2
    opt=None if rank is None else fixed_auc(w,rank)
    if opt is not None and not np.isclose(opt,cap,rtol=0,atol=2.e-13):
        raise ArithmeticError('certificate')
    if solve:
        dp=best_rank(w)
        if dp>cap+2.e-13 or (opt is not None and abs(dp-opt)>2.e-13):
            raise ArithmeticError('ranking recurrence')
        opt=dp
    names=list(packets[0][2])
    raw={q:0. for q in names}
    balanced={q:0. for q in names}
    supported=0
    for (_,_,p),(y,pos,neg,d) in zip(packets,coords):
        if set(p)!=set(names):raise ValueError('common model set')
        weight=scale[pos[:,None],neg[None,:]]
        supported+=int(weight.any())
        for q in names:
            s=np.asarray(p[q],dtype=float)
            if s.shape!=y.shape or not np.isfinite(s).all():raise ValueError('a finite score for every observation')
            a=s[y,None];b=s[~y][None,:]
            win=(a>b)+.5*(a==b)
            raw[q]+=float(win.sum()/d)
            balanced[q]+=float((win*weight).sum()/d)
    return dict(states=alphabet,w=w,keep=v,scale=scale,retained=R,upper=cap,acyclic=rank is not None,
                maximum=opt,rank=rank,packets=len(packets),positive_support=supported,
                raw={q:z/w.sum()for q,z in raw.items()},
                balanced={q:z/v.sum()if R>0 else None for q,z in balanced.items()})
