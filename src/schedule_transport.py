"""S409. Remove copy covariance in a fully specified temporal Gaussian null.

Input order is an evaluator-only segmentation design. The output representation
does NOT randomize a real display or identify counterfactual recordings.
"""
import sys,time
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.signal import lfilter
from first_order import BASE,LCD,tab
from held_appliance import pool
from bag_boundary import aggregate,argprob,preprocess
from contrast_endpoint import smoothhead,LAG
from appliance_eeg import idx,interval,center
from noise_pretraining import features,weights
from antisymmetric_lag import split

OUT=BASE/'s409out'
RELEASE=BASE/'s409features'


@lru_cache(None)
def zero_mean(t):
    """Orthonormal basis of the time-mean-zero plane, same for every item."""
    v=np.ones(t)/np.sqrt(t);v[-1]-=1
    H=np.eye(t)-2*np.outer(v,v)/(v@v)
    return H[:-1]


def covariance(ticks,ids,t):
    """Centered P P.T without creating the large binary windowing matrix."""
    k=int(ids.max())+1
    assert (np.diff(ticks)>0).all()and ids.min()==0
    r=np.bincount(ids,minlength=k)
    if np.any(r!=r[0]):raise ValueError('unequal presentations')
    Q=zero_mean(t)
    H=np.empty((k,t-1,k,t-1))
    a=np.arange(t)
    shift=a[:,None]-a
    positions=[ticks[ids==i]for i in range(k)]
    for i in range(k):
        for j in range(i,k):
            # source_i + local_i = source_j + local_j
            W=(positions[j][None,:]-positions[i][:,None]).ravel()
            count=np.bincount(W[np.abs(W)<t]+t-1,minlength=2*t-1)
            b=Q@count[shift+t-1]@Q.T/r[0]
            H[i,:,j]=b
            H[j,:,i]=b.T
    return H.reshape(k*(t-1),-1)


def dense(ticks,ids,t):
    k=int(ids.max())+1
    r=np.bincount(ids,minlength=k)[0]
    P=np.zeros((k,t,int(ticks.max())+t))
    for u,q in zip(ticks,ids):
        P[q,np.arange(t),u+np.arange(t)]+=1/np.sqrt(r)
    A=np.kron(np.eye(k),zero_mean(t))@P.reshape(k*t,-1)
    return A@A.T


def inverse(C):
    v,U=eigh(C,driver='evd',check_finite=False)
    tol=C.shape[0]*np.finfo(C.dtype).eps*v[-1]
    assert v[0]>=-tol
    q=dict(dimension=len(v),rank=int((v>tol).sum()),minimum=v[0],maximum=v[-1],tol=tol,
            condition=v[-1]/v[0]if v[0]>tol else np.nan,
            energy_ratio=v.mean(),w2_per_dim=np.mean((np.sqrt(np.maximum(0,v))-1)**2))
    if q['rank']<len(v):return None,q
    def apply(z,sign=-1):
        return U@((v**(sign*.5))[:,None]*(U.T@z))
    rng=np.random.default_rng(409)
    e=rng.normal(size=(len(v),3))
    q['residual']=np.linalg.norm(apply(C@apply(e))-e)/np.linalg.norm(e)
    assert q['residual']<1e-7
    return apply,q


def transform(x,W):
    k,t,c=x.shape
    B=zero_mean(t)
    z=W((B@x).reshape(k*(t-1),c))
    return B.T@z.reshape(k,t-1,c)


def check():
    rows=[];rng=np.random.default_rng(409)
    for k in (4,6,12):
        for mode in ('normal','degenerate'):
            ids=np.concatenate([rng.permutation(k)if mode=='normal'else np.arange(k) for j in range(10)])
            ticks=np.arange(len(ids))*5 if mode=='degenerate' else np.r_[0,rng.integers(4,8,len(ids)-1).cumsum()]
            t=21
            C=covariance(ticks,ids,t)
            a=dense(ticks,ids,t)
            diff=np.max(abs(a-C))
            assert diff<1e-11
            W,d=inverse(C)
            assert bool(W)==(mode=='normal')
            rel=orth=inv=np.nan
            if W:
                Z=W(np.eye(len(C)))
                orth=np.max(abs(Z@a@Z.T-np.eye(len(C))))
                x=rng.normal(size=(k,t,3))
                p=rng.permutation(k)
                V,_=inverse(covariance(ticks,p[ids],t))
                b=transform(x,W)
                m=transform(x[np.argsort(p)],V)
                rel=np.max(abs(m[p]-b))
                inv=np.max(abs(transform(b,lambda z:W(z,1))-(x-x.mean(1,keepdims=True))))
                assert max(orth,rel,inv)<1e-7
            rows.append(dict(k=k,mode=mode,gram_difference=diff,orth_error=orth,relabel_error=rel,inverse_error=inv,**d))
    tab(409,'checks',rows)
    print(pd.DataFrame(rows)[['k','mode','dimension','rank','relabel_error']].to_string(index=False),flush=True)


def responses(a,w):
    """Identical frozen flash direction applied to the candidate means.
    Common positive within-block scaling does not affect the winner.
    """
    k=len(a)
    b=a.reshape(k,16,25,31).mean(2)
    z=center(b[:,4:]-b[:,:4].mean(1,keepdims=True))
    return z.reshape(k,-1)@w


def inputs(f,j):
    ids=np.array(f.digits)-1
    t=np.array(f.ticks)-f.ticks[0]
    k=f.k
    d=np.sqrt(len(t)/k)
    with np.load(BASE/'s383features'/f.g/(f.stream+'.npz'))as a:raw=a['sums'].astype(float)/d
    u=np.random.default_rng([40000,k,int(j),0]).normal(size=(t[-1]+400,31))
    v=np.random.default_rng([40000,k,int(j),1]).normal(size=raw.shape)
    # A stationary AR(1) stress: phase law known, not assumed by W.
    eps=np.random.default_rng([409,k,int(j)]).normal(size=u.shape)
    eps[1:]*=np.sqrt(1-.95**2)
    ar=lfilter([1],[1,-.95],eps,axis=0)
    return ids,t,dict(real=raw,clock=aggregate(u,t,ids)/d,colored=aggregate(ar,t,ids)/d,disjoint=v)


def run(name,j,f,save=True):
    g=f.g;k=f.k
    p=OUT/g
    r=RELEASE/g
    p.mkdir(exist_ok=True,parents=True);r.mkdir(exist_ok=True,parents=True)
    dest=p/(f.stream+'.npz')
    if dest.exists():
        with np.load(dest)as old:
            if not old['valid']or(r/dest.name).exists():return
    ids,t,source=inputs(f,j)
    W,q=inverse(covariance(t,ids,400))
    out=dict(**q,valid=int(W is not None),k=k,person=f.person,index=j,
                   first=ids[0],last=ids[-1],cue=f.cue-1)
    w,u=weights(k);o,e=split(w)
    ref=None
    if g in LCD:
        with np.load(BASE/'s387out'/g/'weights.npz')as a:ref=a[str(f.person)]
    def measure(code,x):
        F,_=features(x)
        out[code+'__X']=F
        scores={'first':F@w,'last':F@u,'odd':F@o,'even':F@e,'contrast':smoothhead(x,LAG[g])}
        if ref is not None:scores['linear']=responses(x,ref)
        for key,h in scores.items():out[code+'__'+key]=argprob(h)
    for mode,X in source.items():measure(mode+'_before',X)
    if W:
        # The same matrix is used for all sensors, modes and examples in a block.
        x=np.concatenate([source[v]for v in ['real','clock','colored']]+[np.roll(source['clock'],1,axis=0)],axis=-1)
        A=transform(x,W)
        real,clock,colored,wrong=np.split(A,4,axis=-1)
        for mode,X in [('real',real),('clock',clock),('colored',colored),('wrong',np.roll(wrong,-1,axis=0))]:
            measure(mode+'_after',X)
        out['change_real']=np.linalg.norm(real-source['real'])/np.linalg.norm(source['real'])
        out['change_clock']=np.linalg.norm(clock-(source['clock']-source['clock'].mean(1,keepdims=True)))/np.linalg.norm(source['clock'])
        if save:
            tmp=(r/dest.name).with_suffix('.part')
            with tmp.open('wb')as a:np.savez_compressed(a,transformed=real.astype('float32'))
            tmp.replace(r/dest.name)
    if save:
        tmp=dest.with_suffix('.part')
        with tmp.open('wb')as a:np.savez_compressed(a,**out)
        with np.load(tmp)as a:
            assert np.isfinite(a['clock_before__X']).all()
            if W:assert np.isfinite(a['real_after__X']).all()
        tmp.replace(dest)
    return q


def execute(name,lo=0,hi=None):
    frames=pool(name)[0]
    start=time.monotonic()
    for j in range(lo,len(frames)if hi is None else hi):
        result=run(name,j,frames[j])
        if result and ((j-lo)%100==0 or j==len(frames)-1):
            print(name,j,round(time.monotonic()-start,2),result['rank'],round(result['minimum'],8),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:execute(sys.argv[1],*map(int,sys.argv[2:]))
