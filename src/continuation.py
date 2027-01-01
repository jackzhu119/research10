"""First-passage replay and a design-based randomized continuation audit.

Timesteps correspond to available scores, not to assumptions about hardware
latency. All estimates refer to the logged task, conditional on no effect of
the act of extending a command on its responses.
"""
import numpy as np


def _history(x):
    a=np.asarray(x)
    if a.ndim!=2 or a.shape[0]<2 or not a.size or a.dtype.kind not in 'biuf' or not np.isfinite(a).all():
        raise ValueError("Use at least two complete histories at common times")
    if a.min()<0 or a.max()>1:raise ValueError("Use credits in [0, 1]")
    return a.astype(float)


def _ends(end,n,h):
    q=np.asarray(end)
    if q.dtype.kind not in 'iu' or q.shape!=(n,) or q.min()<1 or q.max()>h:
        raise ValueError("Use one positive integer observed length per action")
    return q.astype(int)


def release(evidence):
    """First 0.9 equal-prior crossing, else at cap. Return lengths and flags."""
    a=np.asarray(evidence)
    if a.ndim!=3 or not a.size or a.shape[-1]<2 or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError("Use finite [commands, times, candidates] cumulative log evidence")
    x=a.astype(float)
    with np.errstate(over='ignore'):
        high=np.exp(x-x.max(2,keepdims=True)).sum(2)<=1/.9
    crossed=high.any(axis=1)
    end=np.where(crossed,high.argmax(axis=1)+1,x.shape[1])
    return end,crossed


def freeze(paths,end):
    v=_history(paths);n,h=v.shape;e=_ends(end,n,h)
    return np.take_along_axis(v,np.minimum(np.arange(h),e[:,None]-1),axis=1)


def exposure(paths,end):
    """Exact conditional means under actual and independently assigned lengths."""
    x=_history(paths);n,h=x.shape;e=_ends(end,n,h)
    by_length=np.bincount(e,minlength=h+1)[1:]
    at=np.cumsum(by_length[::-1])[::-1]
    on=e[:,None]>np.arange(h)
    total=x.mean(0)
    past=np.r_[0.,np.cumsum(by_length*total)[:-1]]
    actual=(x*on).sum(0)
    active=np.divide(actual,at,out=np.full(h,np.nan),where=at>0)
    return dict(active=active,at_risk=at,full=total,
        frozen=freeze(x,e).mean(0),random_frozen=(total*at+past)/n,
        random_active=np.where(at>0,total,np.nan))


def _variance(x,m):
    """SRSWOR sample mean variance, finite-population correction included."""
    n=x.shape[0]
    if type(m)is not int or not 1<=m<=n:raise ValueError("Invalid audit size")
    return ((1-m/n)/m)*x.var(axis=0,ddof=1)


def audit_moments(paths,end,m):
    """Design variance for a plain SRS and a difference estimate at equal cost.

    Complete paths supplied for validation only. m commands in each history
    are sampled without replacement. Capped and uncapped commands are eligible.
    """
    v=_history(paths);n,h=v.shape;e=_ends(end,n,h);a=freeze(v,e)
    d=v-a
    def moments(x):
        return dict(curve=_variance(x,m),average=_variance(x.mean(1),m))
    return dict(plain=moments(v),adjusted=moments(d),
                existing=a.mean(0),target=v.mean(0),
                required=e.sum()+m/n*(n*h-e.sum()),eligible=n*h,ordinary=e.sum())


def estimate(stopped,sample,continued):
    """Field estimator, using only logged starts and the audited continuations.

    stopped is the frozen observable matrix for all commands. sample indexes
    the rows selected BEFORE observing responses. continued is the matching
    full matrix for sample rows only. No clipping of the difference estimate.
    """
    f=_history(stopped)
    rows=np.asarray(sample)
    if (rows.dtype.kind not in 'iu' or rows.ndim!=1 or not len(rows) or
        len(np.unique(rows))!=len(rows) or rows.min()<0 or rows.max()>=len(f)):
        raise ValueError("Use distinct in-range sample indices")
    z=np.asarray(continued)
    if z.shape!=(len(rows),f.shape[1])or z.dtype.kind not in 'biuf' or not np.isfinite(z).all()or z.min()<0 or z.max()>1:
        raise ValueError("Supply a complete credit matrix for precisely the selected sample")
    return dict(plain=z.mean(0),adjusted=f.mean(0)+(z-f[rows]).mean(0))
