"""Linear nearest-centroid baseline from histories of candidate scores.

No device decision, clock index, previous truth or current signal is in the
feature vector. Train across a group of donors and freeze before prediction.
"""
import numpy as np
from scipy.spatial.distance import cdist
from cyclic_history import validate,ranks,ORDERS,split_max


def past(x):
    a=validate(x,3)
    if a.shape[1]!=3:
        raise ValueError('Need three previous complete decisions')
    return ranks(a)


def fit(x,y):
    a=past(x);t=np.asarray(y)
    k=a.shape[2]
    if t.dtype.kind not in 'iu' or t.shape!=(len(a),) or t.min()<0 or t.max()>=k:
        raise ValueError('Expected an in-range integer key per training history')
    num=np.bincount(t.astype(int),minlength=k)
    bank=np.stack([a[t==j].mean(0)for j in np.flatnonzero(num)])
    return num,bank


def predict(model,x):
    a=past(x)
    num,bank=model
    nn=len(a);k=a.shape[-1]
    if num.shape!=(k,)or bank.shape!=(int((num>0).sum()),3,k):
        raise ValueError('Inconsistent score history')
    active=bank.reshape(len(bank),-1)
    def choice(order):
        d=cdist(a[:,list(order)].reshape(nn,-1),active,metric='sqeuclidean')
        p=np.zeros((nn,k));p[:,num>0]=split_max(-d)
        return p
    scores=np.stack([choice(h) for h in ORDERS])
    return dict(centroid=scores[0],permuted=scores.mean(0),
               mode=np.tile(split_max(num),(nn,1)))
