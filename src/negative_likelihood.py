"""S605. Pairwise likelihood comparison for equal-exposure commands.

The extra projected scores z are precomputed ONLY on non-target evidence
for a particular offered pair, as specified by the near and far masks.
Assume independent equal-variance Gaussian scores of means b +/- d/2
with nuisance intercept b, variance d in calibrated likelihood units.
Profiling the intercept over the two orientations, swapping the sign of
the means, yields the addition below. Windows in real EEG can be dependent.
Disjointness relative to a given pair's direct windows is guaranteed by
eligibility(), not by the Gaussian approximation or by downstream merging.
"""
import numpy as np


def likelihood(n,total):
    """n[i,j] counts near-i/far-j events. total is their sum of logits."""
    n=np.asarray(n,float)
    t=np.asarray(total,float)
    if (n.shape!=t.shape or n.ndim!=2 or n.shape[0]!=n.shape[1]or not len(n)or
            not np.isfinite([n,t]).all()or np.any(n<0)or np.any(n!=np.floor(n))or
            np.any((n==0)&(t!=0))):
        raise ValueError('square count and score matrices')
    return 2*(t*n.T-t.T*n)/np.maximum(1.,n+n.T)


def min_margin(v,q):
    v=np.asarray(v,float)
    q=np.asarray(q,float)
    n=v.shape[-1]
    if n<2 or q.shape!=(n,n)or not np.array_equal(q,-q.T)or not np.isfinite(q).all()or not np.isfinite(v).all():
        raise ValueError('need finite antisymmetric pair scores')
    g=v[...,None]-v[...,None,:]+q
    i=np.arange(n)
    g[...,i,i]=np.inf
    return g.min(-1)


def winner(x):
    a=np.asarray(x,float)
    if a.shape[-1]<2 or not np.isfinite(a).all():raise ValueError('invalid choices')
    w=a>=np.max(a,axis=-1,keepdims=True)-1.e-10
    return w/w.sum(-1,keepdims=True)


def compare(a,clock,rate,period,near,far,scores,aux):
    """Return direct and augmented probabilities at every complete rotation.

    Inputs are layout, true clock, sampling rate, events per rotation,
    eligibility matrices and frozen classifier scores, never the answer.
    Direct scores may have multiple rows for several pre-specified heads.
    The deadlines refer to displayed groups. No real-time claim.
    """
    a=np.asarray(a,float)
    t=np.asarray(clock)
    s=np.atleast_2d(np.asarray(scores,float))
    x=np.asarray(aux,float)
    near=np.asarray(near)
    far=np.asarray(far)
    if (a.ndim!=2 or a.shape[1]<2 or not len(a)or t.shape!=(len(a),)or
            t.dtype.kind not in 'iu'or len(np.unique(t))!=len(a)or not np.isin(a,[0,1]).all()
            or not isinstance(period,(int,np.integer))or period<1 or len(a)%period or
            not isinstance(rate,(int,np.integer))or rate<=0 or not np.isfinite(s).all()
            or s.ndim!=2 or s.shape[1]!=len(a)or not np.isfinite(x).all()or x.shape!=(len(a),)):
        raise ValueError('need a complete aligned command')
    if (near.shape!=a.shape or far.shape!=a.shape or near.dtype!=bool or far.dtype!=bool
            or (near&far).any()or np.any((near|far)&(a>0))):
        raise ValueError('invalid pair support')
    # Check independently that for every offered option no enabled slot
    # reuses a sample from any of its direct [0,600 ms) flash windows.
    dt=t.astype(np.int64)[:,None]-t.astype(np.int64)
    collision=((dt>-((rate+3)//4))&(dt<(3*rate+4)//5))
    if np.any((near|far)&((collision.astype(float)@a)>0)):
        raise ValueError('shared samples')
    naive=[];aug=[];support=[]
    for k in range(period,len(a)+1,period):
        if np.ptp(a[:k].sum(0))or a[:k].sum(0).min()<1:raise ValueError('unequal exposures')
        v=s[:,:k]@a[:k]
        mask=np.arange(len(a))<k
        if k<len(a):
            if t[:k].max()>=t[k:].min():raise ValueError('out of order rotation boundary')
            mask&=t+(rate+3)//4<=t[k:].min()
        b=near[mask].astype(float)
        f=far[mask].astype(float)
        count=b.T@f
        total=(b.T*x[mask])@f
        q=likelihood(count,total)
        g=min_margin(v,q)
        ordinary=winner(v)
        # For exact ties the zero-adjustment score reproduces uniform credit.
        identity=winner(min_margin(v,np.zeros_like(q)))
        if not np.array_equal(ordinary,identity):raise ArithmeticError('unstable direct margin tie')
        naive.append(ordinary);aug.append(winner(g))
        support.append(int(np.count_nonzero(np.triu((count>0)&(count.T>0),1))))
    return np.stack([naive,aug],axis=2),np.array(support)
