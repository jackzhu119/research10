"""Two-command assignment concordance on reciprocal stimulus comparisons.

It is an offline model audit. Scores must be frozen. A positive row u in
command a has state i and can be compared with an observable negative j.
Take a row v of state j in command b for which i is an observable negative.
The preference for the observed diagonal over its exchange is the sign of

    (s[a,i] - s[a,j]) + (s[b,j] - s[b,i]).

Every finite row and column effect cancels. This property follows from
ordinary 2x2 interaction contrasts, and is different from averaging the
signs separately. No assumption is made that the two targets could be
swapped in the actual acquisition. The assignment rate measures evidence
on paired observations, not the accuracy or AUC of single decisions.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Pairs:
    state: np.ndarray
    shape: tuple
    left: np.ndarray
    right: np.ndarray
    weight: np.ndarray

    def margins(self, scores):
        z=np.asarray(scores,dtype=float)
        if z.shape!=self.shape:
            raise ValueError('expected one score per positive row and state')
        a,b=self.left,self.right
        i,j=self.state[a],self.state[b]
        p,q,r,s=z[a,i],z[a,j],z[b,j],z[b,i]
        if not all(np.isfinite(x).all() for x in (p,q,r,s)):
            raise ValueError('non-finite score on retained support')
        # Keep the two directions separate for the conventional statistic.
        return np.stack((p-q,r-s),axis=1)

    def evaluate(self,scores):
        m=self.margins(scores)
        if not len(m):
            return dict(auc=np.nan,assignment=np.nan,margin=np.nan,tied=np.nan)
        total=m.sum(axis=1)
        if not np.isfinite(total).all():
            raise ValueError('contrast overflow')
        def mean(x):
            return float(np.average(x,weights=self.weight))
        def credit(v):
            return (v>0)+.5*(v==0)
        return dict(auc=mean(credit(m).mean(axis=1)),
                    assignment=mean(credit(total)),margin=mean(total*.5),
                    tied=mean(total==0))


def couple(state,mass,command=None):
    """Product coupling within each unordered pair, preserving both marginals.

    A positive row can have multiple eligible negatives. The t-th entry in
    'state' indexes its positive and mass[t,j] is the fixed weight on
    a negative j. Structural missing scores are allowed outside support.
    Each pair is counted once with total weight equal to ONE direction.
    """
    t=np.asarray(state);w=np.asarray(mass,dtype=float)
    if w.ndim!=2 or t.shape!=(len(w),) or t.dtype.kind not in 'iu' or not np.isfinite(w).all() or np.any(w<0):
        raise ValueError('integer states and nonnegative comparison matrix')
    n,k=w.shape
    if (t<0).any() or (t>=k).any() or w[np.arange(n),t].any():
        raise ValueError('invalid positive or self-comparison')
    labels=np.arange(n) if command is None else np.asarray(command)
    if labels.shape!=t.shape:
        raise ValueError('one command per positive row')
    ii,jj=np.nonzero(w)
    u=t[ii]
    # Group a sparse list by unordered states, then by direction.
    order=np.lexsort((u,np.maximum(u,jj),np.minimum(u,jj)))
    g=np.minimum(u,jj)*np.int64(k)+np.maximum(u,jj)
    breaks=np.flatnonzero(np.diff(g[order]))+1
    xs=[];ys=[];ws=[]
    if len(order):
        for group in np.split(order,breaks):
            i=min(u[group[0]],jj[group[0]])
            j=max(u[group[0]],jj[group[0]])
            f=u[group]==i
            a=ii[group[f]];b=ii[group[~f]]
            if not len(a) or not len(b):
                raise ValueError('missing reverse direction')
            x=w[a,j];y=w[b,i];s=x.sum()
            if abs(s-y.sum())>1.e-11*max(s,y.sum()):
                raise ValueError('unequal reciprocal mass')
            xs.append(np.repeat(a,len(b)))
            ys.append(np.tile(b,len(a)))
            ws.append((x[:,None]*(y/y.sum())).ravel())
    a=np.concatenate(xs) if xs else np.zeros(0,int)
    b=np.concatenate(ys) if ys else np.zeros(0,int)
    v=np.concatenate(ws) if ws else np.zeros(0,float)
    if np.any(labels[a]==labels[b]):
        raise ValueError('reversed roles in the same command')
    restored=np.zeros_like(w)
    np.add.at(restored,(a,t[b]),v)
    np.add.at(restored,(b,t[a]),v)
    if not np.allclose(restored,w,rtol=1.e-11,atol=0):
        raise ArithmeticError('lost marginal weights')
    return Pairs(t.copy(),w.shape,a,b,v)
