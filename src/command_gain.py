"""A held-person protocol-only benchmark for a command decoder.

Keys are physical display options. This competitor can use the first displayed
set (never role bits) and targets of a separate reference cohort only. It
cannot access the held person's previous labels or any EEG. The numerical
difference to an EEG method is a competition under this declared access.
It cannot identify a causal neural contribution or correct any EEG score.
"""
import numpy as np
from collections import defaultdict

NAMES=('uniform','first','phase','position')


def integers(v):
    x=np.asarray(v)
    if x.ndim!=1 or x.dtype.kind not in 'ui'or not x.size or x.min()<0 or x.max()>10**12:
        raise ValueError('Use nonnegative integer IDs, without missing rows')
    return x.astype(np.int64)


def validate(person,phase,position,first):
    u,h,t=map(integers,(person,phase,position))
    a=np.asarray(first)
    if (a.ndim!=2 or not 2<=a.shape[1]<=256 or not len(u)==len(t)==len(h)==len(a)
        or a.dtype.kind not in 'bui'or not np.isin(a,[0,1]).all()or not a.any(axis=1).all()):
        raise ValueError('Need one nonempty physical first set per command')
    if len(set(zip(u,h,t)))!=len(t):raise ValueError('Duplicate person/phase/position')
    return u,h,t,a.astype(np.uint8)


def peaks(v):
    a=v==np.max(v)
    return a/a.sum()


def credit(a,y):
    y=integers(y)
    if y.max()>=a.shape[-1]or len(y)!=len(a):raise ValueError('Target indices do not match')
    return a[np.arange(len(y)),:,y]


def predict(u,h,t,y,v,b,j,f):
    """Reference person, phase, ordinal, target, then test person, phase,
    ordinal and first masks. No held label or EEG score is accepted.
    """
    v,b,j,f=validate(v,b,j,f)
    u,h,t,y=map(integers,(u,h,t,y))
    if (not len(u)==len(h)==len(t)==len(y) or set(u)&set(v) or
        len(set(zip(u,h,t)))!=len(t)or y.max()>=f.shape[1]):
        raise ValueError('Use a disjoint complete reference set, zero-based targets')
    K=f.shape[1]
    source=defaultdict(lambda:np.zeros(K,int))
    for phase,pos,target in zip(h,t,y):
        source[phase][target]+=1;source[(phase,pos)][target]+=1
    q={k:peaks(r)for k,r in source.items()}
    global_mode=peaks(np.bincount(y,minlength=K))
    mode=np.stack([q.get(i,global_mode)for i in b])
    script=np.stack([q.get((i,k),prior)for i,k,prior in zip(b,j,mode)])
    coverage=np.array([(i,k)in q for i,k in zip(b,j)])
    return np.stack([np.full(f.shape,1./K),f/f.sum(1,keepdims=True),mode,script],axis=1),coverage


def learn(u,h,t,y,f):
    """Choose once on the reference people using equal-person internal LOO."""
    u,h,t,f=validate(u,h,t,f)
    y=integers(y)
    if len(set(u))<2 or len(y)!=len(u)or y.max()>=f.shape[1]:
        raise ValueError('Need matching labelled commands from two or more donors')
    values=[]
    for owner in np.unique(u):
        ii=u==owner
        z,_=predict(u[~ii],h[~ii],t[~ii],y[~ii],u[ii],h[ii],t[ii],f[ii])
        values.append(credit(z,y[ii]).mean(0))
    a=np.mean(values,axis=0)
    choice=int(np.flatnonzero(a>=a.max()-1.e-12)[0])
    return choice,a


def contrast(u,obs,reference):
    """Pair within command before averaging with equal weight per person."""
    v=integers(u);a=np.asarray(obs,float);b=np.asarray(reference,float)
    for y in (a,b):
        if y.shape!=v.shape or not np.isfinite(y).all()or y.min()<0 or y.max()>1:
            raise ValueError('Expected finite command credits between 0 and 1')
    d=a-b
    out=np.column_stack([a,b,1-b,d,d.clip(min=0),(-d).clip(min=0)])
    return np.stack([out[v==i].mean(0)for i in np.unique(v)])
