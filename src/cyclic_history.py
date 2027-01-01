"""An audit for implicit alignment to a repeated experimental script.

No access to previous ground truth, recipient row numbers or the current
EEG in history(). Knowledge of a run-specific calibration script or a
disjoint donor schedule is explicit. This is not a general-purpose decoder.
"""
from itertools import permutations
import numpy as np
from scipy.stats import rankdata
from evidence_rotation import split_max

ORDERS=tuple(permutations(range(3)))


def validate(a,dim):
    x=np.asarray(a)
    if x.ndim!=dim or not x.size or x.shape[-1]<2 or x.dtype.kind not in 'fiub' or not np.isfinite(x).all():
        raise ValueError('Expected finite numbers over two or more candidates')
    return x.astype(float)


def ranks(raw):
    return (rankdata(raw,method='average',axis=-1)-1)/(raw.shape[-1]-1)


def lookup(table):
    w=validate(table,2)
    if len(w)<4 or w.min()<0 or not np.allclose(w.sum(1),1.,atol=1.e-12,rtol=0):
        raise ValueError('Use a normalized schedule with at least four slots')
    return w


def alignment(table,previous):
    """Return phase scores and forecasts using only three prior vectors."""
    p=lookup(table);a=validate(previous,3)
    if a.shape[1:]!=(3,p.shape[1]):raise ValueError('Use exactly three earlier vectors for each forecast')
    # d = 0,1,2 correspond to offsets -3,-2,-1 from each hypothesized phase.
    v=np.stack([np.roll(p,3-j,axis=0)for j in range(3)])
    h=ranks(a)
    eq=np.einsum('mjx,nkx->nmjk',v.transpose(1,0,2),h,optimize=True)
    ix=np.arange(3)
    s=np.stack([eq[:,:,ix,list(b)].sum(-1)for b in ORDERS],axis=1)
    prob=split_max(split_max(s)@p)
    return s[:,0],prob


def history(table,previous):
    """Forecast target solely from alignment, plus two controls."""
    p=lookup(table)
    s,q=alignment(p,previous)
    return dict(ordered=q[:,0],reordered=q.mean(1),phase=split_max(s),
           marginal=np.tile(split_max(p.mean(0)),(len(q),1)))


def probe(table,previous,current):
    """Current score is used by the ordinary and joint competitors only."""
    p=lookup(table);z=validate(current,2)
    a=history(p,previous);s,_=alignment(p,previous)
    if z.shape!=a['ordered'].shape:raise ValueError("Mismatched query shape")
    a.update(eeg=split_max(z),joint=split_max(split_max(s+ranks(z)@p.T)@p))
    return a
