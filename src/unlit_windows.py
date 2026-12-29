"""S601. Candidate-symmetric sample exclusions with no test labels.

Slots may be out of order, but times must be absolute in a file. For
a possible command c, sample eligibility excludes every intersection
with the first ceil(.600 * fs) samples of every flash containing c.
Temporal DC and spatial DC of an input are local to its own 250 ms.
A pair can only read scores in the intersection of eligibility masks.
"""
import numpy as np
from alias_resolver import matrix

SIDE=matrix().astype(int)
R,C=np.divmod(np.arange(36),6)
NEAR=((abs(R[:,None]-R)<=1)&(abs(C[:,None]-C)<=1)).astype(int)
I,J=np.triu_indices(36,1)


def centers(block):
    x=np.asarray(block,float)
    if x.ndim<3 or x.shape[-2]!=5 or x.shape[-1]<2 or not np.isfinite(x).all():
        raise ValueError('five bins by sensors per event')
    y=x-x.mean(-2,keepdims=True)
    y-=y.mean(-1,keepdims=True)
    return y.reshape(*x.shape[:-2],-1)


def from_samples(signal,starts,rate):
    t=np.asarray(starts)
    x=np.asarray(signal)
    if t.dtype.kind not in 'iu'or x.ndim!=2 or rate<20 or not len(t):raise ValueError('time base')
    limits=(np.arange(6)*rate+19)//20
    if t.min()<0 or t.max()+limits[-1]>len(x):raise ValueError('missing samples')
    sums=np.stack([x[t[...,None]+np.arange(a,b)].mean(-2,dtype=float)for a,b in zip(limits,limits[1:])],axis=-2)
    return centers(sums)


def eligibility(display,ticks,rate):
    a=np.asarray(display)
    t=np.asarray(ticks)
    if (a.ndim!=3 or a.shape[2]!=36 or a.shape[:2]!=t.shape or
            not np.isin(a,[0,1]).all() or t.dtype.kind not in 'iu' or
            len(np.unique(t))!=t.size or not isinstance(rate,(int,np.integer))or rate<20):
        raise ValueError('input layout or clock')
    t=t.astype(np.int64)
    y=a.astype(np.int32)
    w=(rate+3)//4;d=(3*rate+4)//5
    delta=t[:,:,None]-t[:,None,:]
    collide=(delta>-w)&(delta<d)
    ban=(collide.astype(np.int32)@y)!=0
    for i,u in enumerate(t):
        others=np.sort(t[np.arange(len(t))!=i].ravel())
        n=np.searchsorted(others,u+w)-np.searchsorted(others,u-d,side='right')
        ban[i,n>0,:]=True
        # Independent check using sorted actual onsets, no incidence product.
        for c in range(36):
            flash=np.sort(np.r_[others,u[a[i,:,c].astype(bool)]])
            ix=np.searchsorted(flash,u+w)-1
            fail=(ix>=0)&(flash[ix]+d>u)if len(flash)else np.zeros(len(u),bool)
            if not np.array_equal(fail,ban[i,:,c]):raise ArithmeticError('overlap discrepancy')
    keep=~ban
    near=keep&((y@SIDE)>0)
    far=keep&((y@NEAR)==0)
    assert not (keep&a.astype(bool)).any()and not (near&far).any()
    return near,far


def train_rows(x,near,far,labels):
    y=np.asarray(labels)
    n,r,c=near.shape
    if (x.shape[:2]!=(n,r)or near.shape!=far.shape or y.shape!=(n,)or
             y.dtype.kind not in 'iu'or y.min()<0 or y.max()>=c):
        raise ValueError('calibration dimensions')
    i=np.arange(n)
    yes=near[i,:,y];no=far[i,:,y]
    if np.any(yes&no):raise ValueError('contradictory masks')
    rows=yes|no
    return x[rows],yes[rows],rows


def paired(x,weight,near,far):
    """Seal comparisons between every pair before testing any prompt."""
    if near.shape!=far.shape or x.shape[:2]!=near.shape[:2]or x.shape[-1]!=len(weight):
        raise ValueError('query dimensions')
    n,r,c=near.shape
    if c!=36 or (near&far).any():raise ValueError('invalid masks')
    scores=np.zeros((n,r))
    estimates=np.zeros((n,len(I)));numbers=np.zeros((n,len(I),2),int)
    for h in range(n):
        b=near[h];d=far[h]
        include=b.any(1)&d.any(1)
        scores[h,include]=x[h,include]@weight
        # Only near-a/far-b or near-b/far-a eligible within each pair.
        count=b.T.astype(int)@d.astype(int)
        total=(b.T*scores[h])@d
        ds=total/np.maximum(1,count)
        good=(count>0)&(count.T>0)
        numbers[h,:,0]=count[I,J]
        numbers[h,:,1]=count[J,I]
        estimates[h]=np.where(good,ds-ds.T,0.)[I,J]
        # Inspect every entry for a literal common-mask reconstruction.
        if h==0:
            for pos,(i,j)in enumerate(zip(I,J)):
                u=b[:,i]&d[:,j];v=b[:,j]&d[:,i]
                val=((x[h,u]@weight).mean()-(x[h,v]@weight).mean())if u.any()and v.any()else 0.
                if abs(estimates[h,pos]-val)>1.e-9:raise ArithmeticError('pair mismatch')
    return scores,estimates,numbers
