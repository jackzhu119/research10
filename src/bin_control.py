"""Reversible event-local control for ordered waveform overlap (S480).

The time columns of the matrix formed by stacking channels and events are
permuted together within each bin. For each bin A, (AP)(AP)' = AA' and
AP1 = A1. This does not preserve an arbitrary time-sensitive estimator.
"""
from functools import lru_cache
import numpy as np
from epoch_reassembly import overlaps


@lru_cache(None)
def fixed_map(fs):
    if fs not in (128,250,256,500,512):raise ValueError('unsupported sampling rate')
    x=np.rint(np.arange(-4,13)*fs/20).astype(int)
    q=x-x[0]
    rng=np.random.default_rng([480,fs])
    pi=np.concatenate([rng.permutation(np.arange(j,k))for j,k in zip(q,q[1:])])
    rev=np.argsort(pi)
    assert np.array_equal(pi[rev],np.arange(q[-1]))
    assert all(np.all((pi[j:k]>=j)&(pi[j:k]<k))for j,k in zip(q,q[1:]))
    for v in (x,q,pi,rev):v.setflags(write=False)
    return x,q,pi,rev


def project(E,q,ordered):
    # A common reduction order makes invariance bitwise testable even
    # when the acquisition was exported as floating point.
    def mean(j,k):
        x=E[:,j:k,:]
        if ordered:x=np.sort(x,axis=1)
        return x.mean(1,dtype=np.float64)
    B=np.stack([mean(j,k)for j,k in zip(q,q[1:])],axis=1)
    a=B[:,4:]-B[:,:4].mean(1,keepdims=True)
    a-=a.mean(2,keepdims=True)
    r=np.sqrt(np.mean(a*a,axis=(1,2),keepdims=True))
    v=np.divide(a,r,out=np.zeros_like(a),where=r>0).reshape(len(E),-1)
    return v.astype(np.float32),B


def baseline(x,b):
    return (x-x[:,:b].mean(1,keepdims=True)).astype(np.float32)


def recover(x,order):
    back=order.argsort()
    D=overlaps(x[order])
    return D[back][:,back]


def sensor(X,t,fs,cz,order):
    x,q,p,inv=fixed_map(fs)
    t=np.asarray(t)
    if t.ndim!=1 or t.dtype.kind not in 'iu' or len(t)!=len(order) or len(t)<2:
        raise ValueError('a list of native onset samples is required')
    if not np.array_equal(np.sort(order),np.arange(len(t))):raise ValueError('order')
    if t.min()+x[0]<0 or t.max()+x[-1]>len(X):raise ValueError('out of bounds')
    a=X[t[:,None]+np.arange(x[0],x[-1])]
    if not np.isfinite(a).all()or not 1<=cz<=X.shape[1]:raise ValueError('signal or channel')
    b=a[:,p,:]
    c=b[:,inv,:]
    if not np.array_equal(a,c):raise ValueError('inverse failed')
    f,M=project(a,q,True);h,N=project(b,q,True)
    if not np.array_equal(M,N)or not np.array_equal(f,h):
        raise AssertionError('ordered bin reductions failed')
    _,L=project(a,q,False);_,R=project(b,q,False)
    scale=float(abs(a).max())
    err=float(abs(L-R).max())/(scale or 1.)
    r=[baseline(d[:,:,cz-1],q[4])for d in (a,b,c)]
    G,Gp,Gi=(recover(z,order)for z in r)
    if not np.array_equal(G,Gi):raise AssertionError('inverse readout')
    return f,r[0],G,Gp,err


def simulation(t,fs,order,rng):
    x,q,p,inv=fixed_map(fs)
    t=t-t.min()
    v=rng.normal(size=int(t.max()+q[-1]))
    e=v[t[:,None]+np.arange(q[-1])]
    D,H=[recover(baseline(z,q[4]),order)for z in (e,e[:,p])]
    return D,H


def physical(t,fs):
    _,q,_,_=fixed_map(fs)
    delta=t[None,:]-t[:,None]
    return np.where((delta>0)&(delta<=q[-1]//2),delta,0)


def graph(d,width):
    return np.stack([(d>0).sum(-2),(d>0).sum(-1),
                     d.sum(-2)/width,d.sum(-1)/width],axis=-1).astype(np.float32)


def censored(d,width):
    if d.ndim<2 or d.shape[-1]!=d.shape[-2]or (d<0).any()or (d>width//2).any():
        raise ValueError('expected a nonnegative lag matrix up to the half window')
    x=np.where(d>0,d,width//2+1)
    # A terminal epoch and a long delay are indistinguishable here.
    return x.min(-1),x.min(-2)
