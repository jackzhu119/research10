"""S399. Protocol utilities for finite-choice audits. Neither EEG nor access to labels is
required to construct schedules. This is offline research code. It does not control hardware.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Experiment:
    # The public side consists only of the delivered identifiers, with optional timing.
    order:np.ndarray
    ticks:np.ndarray
    # These arrays are evaluator-only. Never make them predictor features.
    cue:np.ndarray
    family:np.ndarray
    probability:np.ndarray


def design(rng,n,k,passes,spacing=70,jitter=0):
    if not (n>=1 and k>=2 and passes>=1 and 0<=jitter<spacing):raise ValueError('design')
    order=rng.random((n,passes,k)).argsort(2)
    for r in range(1,passes):
        same=order[:,r,0]==order[:,r-1,-1]
        # Draw a valid continuation uniformly under a single no-repeat constraint.
        # Uniform choice of SWAP position is necessary to preserve the conditional law.
        change=np.flatnonzero(same)
        at=rng.integers(1,k,len(change))
        order[change,r,0],order[change,r,at]=order[change,r,at],order[change,r,0]
    order=order.reshape(n,-1)
    intervals=rng.integers(spacing-jitter,spacing+jitter+1,size=(n,passes*k-1))
    ticks=np.c_[np.zeros(n,int),np.cumsum(intervals,axis=1)]
    return order,ticks


def experiment(seed,n,k,passes=10,scheme='independent',jitter=0,alpha=None):
    """Draw independent schedules or uniform-policy matched sets.
    Within a matched set cues are dependent. Do not expose group progress,
    unit identity, other answers in the set, or the key to the predictor.
    """
    streams=np.random.SeedSequence(seed).spawn(3)
    rng,keys,shuffle=map(np.random.default_rng,streams)
    order,tick=design(rng,n,k,passes,jitter=jitter)
    if scheme=='crossed':
        y=np.concatenate([keys.permutation(k)for _ in range(n)])
        idx=np.repeat(np.arange(n),k)
        ix=shuffle.permutation(len(y))
        return Experiment(order[idx[ix]],tick[idx[ix]],y[ix],idx[ix],np.full(len(y),1/k))
    if scheme=='independent':alpha=0.
    elif scheme!='coupled' or alpha is None or not 0<=alpha<=1:raise ValueError('assignment policy')
    y=np.where(keys.random(n)<alpha,order[:,0],keys.integers(k,size=n))
    p=alpha*(y==order[:,0])+(1-alpha)/k
    return Experiment(order,tick,y,np.arange(n),p)


def audit_crossed(u,k):
    """A finite-design certificate for any frozen function of the specified order and ticks.
    A waveform-only guarantee needs identical replay null stimuli and no extra model inputs.
    """
    n=len(u.cue)
    if u.order.shape[0]!=n or u.ticks.shape!=u.order.shape or n!=len(u.family):raise ValueError('shape')
    if n%k or k<2:raise ValueError('noncrossed count')
    a=np.argsort(u.family).reshape(-1,k)
    if (len(np.unique(u.family))!=len(a) or (np.ptp(u.family[a],axis=1)>0).any()
          or not np.all(np.sort(u.cue[a],axis=1)==np.arange(k))):raise ValueError('not a full crossing')
    for x in [u.order,u.ticks]:
        if np.any(x[a]!=x[a[:,0],None,:]):raise ValueError('changed schedule within family')
    return 1/k


def isolated_split(e,train):
    train=np.asarray(train,dtype=bool)
    if not train.any()or train.all()or len(e.family)!=len(train):raise ValueError('split')
    if set(e.family[train])&set(e.family[~train]):raise ValueError('shared matched set')
    # Exact repetitions across families, even if the family field is wrong.
    for a in [e.order,np.c_[e.order,e.ticks]]:
        t={r.tobytes()for r in a[train]}
        if any(r.tobytes()in t for r in a[~train]):raise ValueError('shared physical sequence')
    return True


def uniform_value(hit,propensity,k,min_support):
    """Horvitz-Thompson. Reject zero-support and unknown propensities.
    Positive probabilities at realized pairs do not imply global positivity.
    """
    a=np.asarray(hit,float)
    q=np.asarray(propensity,float)
    if not (k>=2 and 0<min_support<=1/k):raise ValueError('policy without full support')
    if a.shape!=q.shape or not a.size or not np.all((q>=min_support)&(q<=1)):
        raise ValueError('invalid or unknown assignment probabilities')
    if not np.all((0<=a)&(a<=1)):raise ValueError('must score fractional command hits')
    w=1/(k*q)
    return np.mean(a*w),np.square(w.sum())/np.sum(w**2)


def bounds(conditional,support):
    """For each fixed design, uniform cue. Every supported cell must have an
    identified expected hit probability. This is NOT an empirical cell-count rule.
    """
    a=np.asarray(conditional,dtype=float)
    b=np.asarray(support,dtype=bool)
    if a.ndim!=2 or a.shape!=b.shape or not b.any(1).all()or not a.size or a.shape[1]<2:
        raise ValueError('support')
    if not np.all((0<=a[b])&(a[b]<=1)):raise ValueError('observed cell not identified')
    return np.where(b,a,0).mean(),np.where(b,a,1).mean()


def invariant_readout(evidence,identity,k):
    """Additive anonymous event scores, normalized per candidate, independent of row order.
    Ties are fractional. Exact structural invariance concerns scores, not response distributions.
    """
    v,d=np.asarray(evidence),np.asarray(identity)
    if v.ndim!=2 or d.shape!=v.shape or not np.issubdtype(d.dtype,np.integer) or k<2:raise ValueError('shape')
    if d.min()<0 or d.max()>=k or not np.isfinite(v).all():raise ValueError('identity')
    m=np.eye(k)[d]
    count=m.sum(1)
    if (count==0).any():raise ValueError('unobserved candidate')
    w=np.einsum('bt,btk->bk',v,m)/count
    a=np.isclose(w,w.max(1,keepdims=True),rtol=0,atol=1e-10)
    return a/a.sum(1,keepdims=True)
