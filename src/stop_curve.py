"""Evaluate finite, logged command histories without imputing future EEG.

Run on one person and visit at a time. Scores may be accuracies, probabilities
of a particular target within tied best choices, or other credits in [0, 1].
The last value of a stopped command is held fixed for the freeze policy.
"""
import numpy as np


def _array(value,dim):
    x=np.asarray(value)
    if x.ndim!=dim or not x.size or x.dtype.kind not in 'fibu' or not np.isfinite(x).all():
        raise ValueError("Use a nonempty array of finite measurements")
    if x.min()<0 or x.max()>1:
        raise ValueError("Credits or membership flags must be between zero and one")
    return x.astype(float)


def curve(paths,horizon=None):
    """Compare active-only, freeze-on-completion and unconstrained continuation.

    Each path begins at the same tick and includes its last tick. The
    interval for a hypothetical longer exposure fixes the observed active
    commands and imposes no assumptions about those already stopped.
    """
    v=[_array(t,1)for t in paths]
    if not v:raise ValueError("At least one path required")
    h=max(map(len,v))
    if horizon is None:horizon=h
    if type(horizon)is not int or horizon<h:
        raise ValueError("Horizon must be an integer covering all observed credits")
    n=len(v);ends=np.zeros(horizon+1,int);last=np.zeros(horizon+1)
    acc=np.zeros(horizon)
    for x in v:
        k=len(x);ends[k]+=1;last[k]+=x[-1];acc[:k]+=x
    done=np.cumsum(ends[:-1]);old=np.cumsum(last[:-1]);at=n-done
    avg=np.divide(acc,at,out=np.full(len(at),np.nan),where=at>0)
    prev=np.divide(old,done,out=np.full(len(done),np.nan),where=done>0)
    all_started=(acc+old)/n
    return dict(at_risk=at,coverage=at/n,active=avg,earlier=prev,frozen=all_started,
                shift=all_started-avg,lower=acc/n,upper=(acc+done)/n)


def matched(members,lag):
    """Compare stopping to continuing commands at the identical index.

    members contains one vector per action, indexed from its first display.
    A panel with no comparison at one of the stops has NaN control, not zero.
    lag is the number of intervening display ticks to step back from the last.
    """
    if type(lag)is not int or lag<0:raise ValueError("Specify a nonnegative whole-display lag")
    data=[_array(t,1)for t in members]
    if not data:raise ValueError("Use one or more membership vectors")
    n=np.asarray(list(map(len,data)))
    at=np.full(len(n),np.nan);ctrl=at.copy();count=np.zeros(len(n),int)
    for k in np.unique(n):
        if k<=lag:continue
        idx=np.flatnonzero(n==k);other=np.flatnonzero(n>k)
        count[idx]=len(other)
        pos=k-1-lag
        at[idx]=[data[i][pos]for i in idx]
        if len(other):
            ctrl[idx]=np.mean([data[i][pos]for i in other])
    return dict(position=n-1-lag,ended=at,continuing=ctrl,difference=at-ctrl,pairs=count)
