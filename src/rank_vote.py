"""Read a split-command vote without comparing incompatible fold scales.

Within a held fold of size m the sum of 2*midrank_i-m-1 over positives
is twice the Mann-Whitney hit count (ties half) minus p*(m-p).
Record this excess, not a ratio. Every contribution uses two predictions
made by the same fit. Inputs are held scores for the diagnostic only.
This does not undo dependence between fits for other folds. A mixed-fold
command is never a simulation of a previously unseen online command.
"""
import numpy as np
from scipy.stats import rankdata
from role_exposure import incidence


def ballot(design,scores,fold):
    x=incidence(design).astype(np.int64)
    s=np.asarray(scores);f=np.asarray(fold)
    if s.ndim!=2 or s.shape[1]!=len(x)or not len(s)or s.dtype.kind not in 'fiu'or not np.isfinite(s).all():
        raise ValueError('Scores must be finite fits by flashes')
    if f.shape!=(len(x),)or f.dtype.kind not in 'iuU':
        raise ValueError('One fold ID for every flash')
    d=np.zeros(x.shape[1],dtype=np.int64)
    z=np.zeros((len(s),len(d)),dtype=np.int64)
    for k in np.unique(f):
        h=f==k;m=int(h.sum());a=x[h]
        v=(2*rankdata(s[:,h],axis=1,method='average')).astype(np.int64)-m-1
        z+=v@a
        p=a.sum(0)
        d+=p*(m-p)
    if (abs(z)>d).any():raise ArithmeticError('Impossibly large excess')
    best=z==z.max(1,keepdims=True)
    return dict(excess=z,pairs=d,winners=best,credit=best/best.sum(1,keepdims=True))
