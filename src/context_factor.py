"""S779-780. Separate additive current and historical contributions.

A donor sequence is a finite population. Under uniform independent order
each prior slot sees every *other* packet equally often. Squared-distance
centroids on the augmented records therefore need no random sampling.
"""
import numpy as np
from itertools import permutations
from scipy.spatial.distance import cdist
from cyclic_history import ranks,validate,split_max


def view(raw):
    a=validate(raw,2)
    if len(a)<4:raise ValueError('Use runs with four or more packets')
    return ranks(a)


def arrays(raw):
    a=view(raw);i=np.arange(3,len(a))
    h=a[i[:,None]-[3,2,1]]
    return h,a[3:],(a.sum(0)-a[3:])/(len(a)-1)


def fit(rows):
    items=[];labels=[]
    for raw,y in rows:
        previous,current,balanced=arrays(raw)
        t=np.asarray(y)
        if (t.shape!=(len(raw)-3,)or t.dtype.kind not in 'iu' or t.min()<0
            or t.max()>=current.shape[1]):raise ValueError('Use labels of eligible donor queries')
        labels.append(t)
        items.append(np.concatenate([previous,current[:,None],balanced[:,None]],1))
    if not items:raise ValueError('Need training packets')
    u=np.concatenate(labels);x=np.concatenate(items)
    active=np.unique(u)
    centers=np.stack([x[u==j].mean(0)for j in active],axis=1)
    return active,centers


def contributions(model,raw):
    a=view(raw)
    active,bank=model
    if bank.shape!=(5,len(active),a.shape[-1]):raise ValueError('Bank mismatch')
    return np.stack([-cdist(a,b,'sqeuclidean')for b in bank])


def parts(s):
    a,b,c,w,t=s
    h=a[:-3]+b[1:-2]+c[2:-1]
    m=t[:-3]+t[1:-2]+t[2:-1]
    return w[3:],h,m


def measured(s):
    w,h,m=parts(s)
    return np.stack([split_max(v)for v in [w,h,h+w,m+w]])


def shuffled_now(s):
    w,h,_=parts(s)
    return np.stack([np.broadcast_to(split_max(w).mean(0),w.shape),
               split_max(w[None]+h[:,None]).mean(1)])


def direct(s):
    """Reference for small runs. Does not need labels."""
    a,b,c,w,t=s
    out=[]
    for i in range(3,len(w)):
        x,y,z=np.array(list(permutations([j for j in range(len(w))if j!=i],3))).T
        p=a[x]+b[y]+c[z]
        q=t[x]+t[y]+t[z]
        out.append([split_max(r).mean(0)for r in [p,p+w[i],q+w[i]]])
    return np.transpose(out,(1,0,2))
