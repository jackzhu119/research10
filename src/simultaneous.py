"""Exact top-one risk for a simultaneous balanced holdout of repeated flashes.

The scoring rule sees a graph and the training roles only. The evaluation
has m choices per axis and one positive on each axis. Each of m*d options
has K exposures, of which h are selected uniformly without replacement,
independently across options. A challenge code can be a single flashed
object or a Cartesian product such as row x column. Within a draw ALL
held flashes have the SAME training data. Unselected repeated exposures of
the same command are in training. This is a split diagnostic.

Condition on held repetitions of just the positive options. The positive
training set is then fixed. Other training roles are negative. Given the
graph, any fixed neural scores, and fixed additive coefficient for contact
with at least one training positive, the random scores of competing options
are conditionally independent. Let l_j and t_j be probabilities that option
j falls below the true option and ties it, respectively. The coefficient
of x^r in product_j(l_j + t_j x) is the probability of exactly r other
winners with no one beating the true option. Integration on [0,1] gives
credit 1/(r+1) on each tie. Cartesian winner sets factor by axis. Average
their products over all possible positive subsets. This computes a finite
expectation without enumerating assignments of the negative options.
"""
from functools import lru_cache
from itertools import combinations,product
from math import comb
import numpy as np


@lru_cache(maxsize=64)
def _subsets(k,h):
    a=np.array(list(combinations(range(k),h)),dtype=np.intp)
    a.flags.writeable=False
    return a


def cartesian(mask,cue):
    """Infer two axes from disjointness of the flashes; check the entire codebook."""
    z=np.asarray(mask)
    if z.ndim!=2 or not np.isin(z,[0,1]).all() or not 0<=cue<z.shape[1]:
        raise ValueError('invalid incidence matrix or cue')
    rows,inv,counts=np.unique(z.astype(int),axis=0,return_inverse=True,return_counts=True)
    inv=inv.ravel()
    if len(rows)%2 or len(set(counts))!=1:raise ValueError('unbalanced codes')
    m=len(rows)//2
    within=(rows@rows[0]==0)
    within[0]=True
    ix=np.r_[np.flatnonzero(within),np.flatnonzero(~within)]
    if within.sum()!=m or m<2 or z.shape[1]!=m*m:raise ValueError('not a square product')
    code=rows[ix].reshape(2,m,-1)
    if not np.all(code.sum(1)==1) or not np.all(code[0]@code[1].T==1):
        raise ValueError('missing or repeated product cell')
    a=np.stack([np.flatnonzero(inv==i)for i in ix]).reshape(2,m,-1)
    return a,code[:,:,int(cue)].argmax(1)


def objects(ids,cue):
    """Single axis, zero-indexed integer flash identities."""
    ids=np.asarray(ids)
    if ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or ids.min()<0:
        raise ValueError('nonnegative flash IDs')
    q,n=np.unique(ids,return_counts=True)
    if len(q)<2 or np.any(q!=np.arange(len(q))) or not 0<=cue<len(q) or np.ptp(n):
        raise ValueError('balanced consecutive IDs required')
    return np.stack([np.flatnonzero(ids==i)for i in q])[None,:,:],np.array([cue])


def _inputs(ix,target,h,graph,wave,beta):
    v=np.asarray(ix);y=np.asarray(target);G=np.asarray(graph)
    s=np.asarray(wave,dtype=float)
    if v.ndim!=3 or v.dtype.kind not in 'iu' or not np.array_equal(np.sort(v.ravel()),np.arange(v.size)):
        raise ValueError('each event must belong to one option')
    a,m,k=v.shape
    if a not in (1,2) or m<2 or y.shape!=(a,) or y.dtype.kind not in 'iu' or (y<0).any() or (y>=m).any():
        raise ValueError('one true option per axis')
    if not isinstance(h,(int,np.integer)) or not 1<=h<=k:raise ValueError('invalid number held')
    if G.dtype!=bool or G.shape!=(v.size,v.size) or np.any(G.diagonal())or not np.array_equal(G,G.T):
        raise ValueError('undirected loop-free boolean matrix required')
    if s.shape!=(v.size,)or not np.isfinite(s).all()or not np.isfinite(float(beta)):
        raise ValueError('finite scores and coefficient required')
    return v,y,G,s,float(beta)


def tie_integral(lower,equal):
    """Integrate the product, with final array dimension indexing competitors."""
    p=np.asarray(lower,dtype=float);q=np.asarray(equal,dtype=float)
    if p.ndim<1 or p.shape!=q.shape or not np.isfinite(p+q).all() or np.any((p<0)|(q<0)|(p+q>1+1.e-14)):
        raise ValueError('invalid competitor probabilities')
    n=p.shape[-1];out=np.zeros(p.shape[:-1]+(n+1,))
    out[...,0]=1
    for j in range(n):
        out[...,1:j+2]=out[...,1:j+2]*p[...,j,None]+out[...,:j+1]*q[...,j,None]
        out[...,0]*=p[...,j]
    return out@(1/np.arange(1,n+2,dtype=float))


def expected(ix,target,h,graph,wave,beta):
    """Expectation of [contact-only, wave-only, wave-minus-contact penalty]."""
    v,y,G,s,b=_inputs(ix,target,h,graph,wave,beta)
    d,m,k=v.shape
    subs=_subsets(k,h);n=len(subs)
    bases=np.array(list(product(range(n),repeat=d)),dtype=int)
    positive=v[np.arange(d),y]
    left=np.ones((len(bases),d,k),bool)
    left[np.arange(len(bases))[:,None,None],np.arange(d)[None,:,None],subs[bases]]=False
    hit=(left.reshape(len(bases),-1).astype(np.int32)@G[positive.ravel(),:].astype(np.int32))>0
    result=np.ones((len(bases),3))
    for axis in range(d):
        pos=np.r_[int(y[axis]),np.flatnonzero(np.arange(m)!=y[axis])]
        members=v[axis,pos][:,subs]
        # Sum in a fixed order: a single subset index per item.
        x=s[members]
        c=hit[:,members]
        safe=h-c.sum(-1)
        eeg=np.broadcast_to(x.sum(-1),safe.shape)
        joint=(x[None]-b*c).sum(-1)
        for j,value in enumerate((safe,eeg,joint)):
            real=value[np.arange(len(bases)),0,bases[:,axis]]
            rest=value[:,1:]
            lower=(rest<real[:,None,None]).mean(-1)
            tie=(rest==real[:,None,None]).mean(-1)
            result[:,j]*=tie_integral(lower,tie)
    return result.mean(0)


def panel_votes(held,graph,training_roles,wave,beta):
    """Explicit one-split scorer. Test labels are removed by its caller."""
    q=np.asarray(held)
    y=np.asarray(training_roles)
    if q.ndim!=4 or y.shape!=(len(q),graph.shape[0])or y.dtype!=bool:
        raise ValueError('one training mask for each held panel')
    flat=q.reshape(len(q),-1)
    if y[np.arange(len(q))[:,None],flat].any():
        raise ValueError('held item present in training')
    # Only training positives can be neighbors. No test-test information.
    hit=(graph[flat]&y[:,None,:]).any(axis=-1).reshape(q.shape)
    z=wave[q]
    return np.stack([(~hit).sum(-1),z.sum(-1),(z-beta*hit).sum(-1)],axis=-1)


def empirical(ix,target,h,graph,wave,beta,draws=256,seed=554):
    """Literal simulation, or all draws for tiny cases when draws=None."""
    v,y,G,s,b=_inputs(ix,target,h,graph,wave,beta)
    d,m,k=v.shape
    if draws is None:
        if comb(k,h)**(d*m)>100000:raise ValueError('tiny examples only')
        subs=_subsets(k,h)
        z=np.array(list(product(range(len(subs)),repeat=d*m)),int)
        select=subs[z.reshape(len(z),d,m)]
    else:
        if not isinstance(draws,(int,np.integer)) or draws<1:raise ValueError('positive draw count')
        select=np.sort(np.random.default_rng(seed).random((draws,d,m,k)).argsort(-1)[...,:h],axis=-1)
    held=np.take_along_axis(v[None],select,axis=-1)
    roles=np.zeros((len(held),v.size),bool)
    roles[:,v[np.arange(d),y].ravel()]=True
    roles[np.arange(len(held))[:,None],held.reshape(len(held),-1)]=False
    votes=panel_votes(held,G,roles,s,b)
    win=votes==votes.max(axis=2,keepdims=True)
    credit=win[:,np.arange(d),y,:]/win.sum(2)
    return credit.prod(1).mean(0)


@lru_cache(maxsize=64)
def _hypergeom(k,h):
    """Row s is the count law for h draws among k instances, s of them safe."""
    den=comb(k,h)
    a=np.array([[comb(s,r)*comb(k-s,h-r)/den for r in range(h+1)]for s in range(k+1)])
    a.flags.writeable=False
    return a


def opportunity(ix,target,h,graph):
    """Schedule-only expected top-one for no positive training neighbor.

    Only the h held occurrences of each positive option must be enumerated.
    A competitor with s safe occurrences has a hypergeometric safe count.
    No EEG score, fit, intercept or log odds coefficient enters this forecast.
    """
    v,y,G,_,_=_inputs(ix,target,h,graph,np.zeros(np.asarray(ix).size),0.)
    d,m,k=v.shape
    chosen=np.array(list(product(combinations(range(k),h),repeat=d)),int)
    positive=v[np.arange(d),y]
    members=positive[np.arange(d)[None,:,None],chosen]
    train=np.ones((len(chosen),d,k),bool)
    train[np.arange(len(chosen))[:,None,None],np.arange(d)[None,:,None],chosen]=False
    unsafe=train.reshape(len(chosen),-1)@G[positive.ravel()]
    prob=np.ones(len(chosen))
    pmf=_hypergeom(k,h)
    cdf=np.cumsum(pmf,axis=1)-pmf
    for a in range(d):
        correct=(~unsafe[np.arange(len(chosen))[:,None],members[:,a]]).sum(1)
        other=v[a,np.arange(m)!=y[a]]
        remaining=(~unsafe[:,other]).sum(-1)
        lower=cdf[remaining,correct[:,None]]
        tied=pmf[remaining,correct[:,None]]
        prob*=tie_integral(lower,tied)
    return float(prob.mean())
