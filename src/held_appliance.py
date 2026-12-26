"""S400. Cross-person controls. pyRiemann 0.7, scikit-learn 1.8, 31 scalp channels.
This is an averaged native epoch analogue. It cannot restore continuous filtering, ASR or excluded sensors.
Temporary arrays never include full recordings.
"""
import os,sys,itertools,time,warnings,gc
from pathlib import Path
import numpy as np
import pandas as pd
import pyriemann
from pyriemann.estimation import XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from sklearn.svm import SVC
from first_order import BASE,tab,blocks,load_records,LCD
from bag_boundary import aggregate,preprocess
from noise_pretraining import features,weights
from appliance_eeg import idx,interval,hit

OUT=BASE/'s400out'
T=400
N=31


def shrink(C,n):
    """OAS on already centered population covariances. Same formula as sklearn 1.8."""
    p=C.shape[-1]
    tr=np.trace(C,axis1=-2,axis2=-1)/p
    alpha=(C*C).mean(axis=(-2,-1))
    den=(n+1)*(alpha-tr**2/p)
    rho=np.minimum(1,np.divide(alpha+tr**2,den,out=np.ones_like(den),where=den>0))
    return C*(1-rho)[...,None,None]+np.eye(p)*(tr*rho)[...,None,None]


def xd(cov=None):
    return XdawnCovariances(nfilter=5,estimator='oas',xdawn_estimator='oas',baseline_cov=cov)


def moments(X):
    """Channels x time, retain order-independent within-example statistics."""
    n,c,t=X.shape
    assert (c,t)==(N,T)
    G=np.empty((n,c,c));mu=np.empty((n,c))
    for j in range(0,n,128):
        w=X[j:j+128]
        G[j:j+len(w)]=w@w.transpose(0,2,1)/t
        mu[j:j+len(w)]=w.mean(2)
    return G,mu


def project(X,G,mu,y,train):
    a=mu[train].mean(0)
    C=G[train].mean(0)-np.outer(a,a)
    baseline=shrink(C,len(train)*T)
    means=np.stack([np.mean(X[train[y[train]==j]],axis=0)for j in [0,1]])
    return xd(baseline).fit(means,np.array([0,1]))


def maps(model,X):
    B=model.Xd_.filters_
    Y=model.P_
    out=np.empty((len(X),20,20))
    for i in range(0,len(X),128):
        Z=B@X[i:i+128]
        a=np.concatenate([np.broadcast_to(Y,Z.shape),Z],1)
        a-=a.mean(2,keepdims=True)
        out[i:i+len(a)]=shrink((a@a.transpose(0,2,1))/T,T)
    return out


def parity():
    rng=np.random.default_rng(400)
    out=[]
    for ref in (False,True):
        n=124
        x=rng.normal(size=(n,N,T))
        if ref:x-=x.mean(1,keepdims=True)
        x-=x.mean(2,keepdims=True)
        y=(np.arange(n)%4==2).astype(int)
        fit=xd().fit(x,y)
        G,mu=moments(x)
        f=project(x,G,mu,y,np.arange(n))
        v=(fit.Xd_.filters_*f.Xd_.filters_).sum(1)
        flip=np.sign(v)
        assert np.min(np.abs(v))>1-1e-8
        s=np.tile(flip,2)
        a=fit.transform(x)
        b=maps(f,x)*s[:,None]*s[None,:]
        c=f.transform(x)
        err=max(abs(a-b).max(),abs(c-maps(f,x)).max())
        u=TangentSpace(metric='riemann').fit_transform(a)
        r=TangentSpace(metric='riemann').fit_transform(b)
        assert err<1.e-7 and np.max(abs(u-r))<1e-6
        out.append(dict(car=int(ref),version=pyriemann.__version__,trials=n,max_covariance_error=err,
                   max_embedding_error=np.max(abs(u-r)),min_abs_cos=np.min(abs(v))))
    tab(400,'implementation',out)
    print(out)


from functools import lru_cache

@lru_cache(None)
def pool(name):
    d=load_records(BASE/'s281')
    groups=LCD if name=='LCD'else (name,)
    frames=[f for g in groups for f in blocks(d,g,'Q')]
    names=np.array([f.g+str(f.person)for f in frames])
    y=np.array([f.cue-1 for f in frames])
    folds=np.empty(len(y),int)
    for g in groups:
        who=sorted(set(f.person for f in frames if f.g==g))
        for i,p in enumerate(who):folds[names==g+str(p)]=i%5
    assert len(set(f.stream for f in frames))==len(frames)
    return frames,names,y,folds


def data(name,mode,select=None):
    frames,people,y,folds=pool(name)
    k=frames[0].k
    query=np.arange(len(frames))if select is None else np.asarray(select)
    result=np.empty((len(query),k,N,T),dtype='float64')
    for i,j in enumerate(query):
        f=frames[j]
        rng=np.random.default_rng([40000,k,int(j),int(mode=='disjoint')])
        if mode.startswith('real'):
            with np.load(BASE/'s383features'/f.g/(f.stream+'.npz'))as z:S=z['sums']
        elif mode=='clock':
            t=np.array(f.ticks)-f.ticks[0]
            source=rng.standard_normal((t[-1]+T,N))
            S=aggregate(source,t,np.asarray(f.digits)-1)
        elif mode=='disjoint':
            S=rng.standard_normal((k,T,N))*np.sqrt(10.)
        else:raise ValueError(mode)
        q=preprocess(S)/10
        if mode!='real_unscaled':q/=np.sqrt(np.mean(q*q))
        result[i]=q.transpose(0,2,1)
    assert np.isfinite(result).all()
    return result.reshape(-1,N,T),np.eye(k,dtype='i')[y[query]].ravel(),people[query],folds[query],k


def chunks(idx,k):
    return (idx[:,None]*k+np.arange(k)).ravel()


def fold_list(name,people,folds):
    yield 'full',np.array([],int)
    for i,p in enumerate(sorted(set(people))):
        yield 'p%02d'%i,np.flatnonzero(people==p)
    for size in (1,2):
        for pair in itertools.combinations(range(5),size):
            yield 'g'+''.join(map(str,pair)),np.flatnonzero(np.isin(folds,pair))


def scores(model,space,svm,X):
    block=[]
    for k in range(0,len(X),640):
        c=maps(model,X[k:k+640])
        block.append(svm.decision_function(space.transform(c)))
    return np.concatenate(block)


def readout(name,mode,kind):
    OUT.mkdir(exist_ok=True)
    def dest(key):return OUT/('%s-%s-%s.npz'%(name,mode,key))
    frames,r,yq,folds=pool(name)
    if all(dest(key).exists()for key,q in fold_list(name,r,folds)):return
    start=time.monotonic()
    X,y,people,folds,k=data(name,mode)
    G,mu=moments(X)
    assert np.array_equal(people,r)
    A=np.arange(len(people))
    jobs=list(fold_list(name,people,folds))
    for j,(key,test) in enumerate(jobs):
        if kind=='pilot' and key!='p00':continue
        if kind=='group' and key[0]=='p':continue
        if kind=='loso' and key[0]=='g':continue
        if dest(key).exists():continue
        if mode=='real_unscaled'and key[0]=='g':continue
        tic=time.monotonic()
        tr=np.setdiff1d(A,test)
        assert not(set(people[tr])&set(people[test]))
        it=chunks(tr,k)
        iq=chunks(test,k)
        model=project(X,G,mu,y,it)
        c=maps(model,X)
        with warnings.catch_warnings(record=True)as w:
            warnings.simplefilter('always')
            space=TangentSpace(metric='riemann')
            feat=space.fit_transform(c[it])
        notes=[str(u.message)for u in w]
        assert all('converge'in n or 'iterations'in n for n in notes),notes
        t1=time.monotonic()
        svm=SVC(kernel='linear',C=1.,cache_size=400).fit(feat,y[it])
        assert svm.fit_status_==0
        result=dict(train_n=len(tr),held_indices=test,tangent_warnings=len(notes),
                    residual=np.linalg.norm(feat.mean(0)),sv=svm.n_support_,condition=np.linalg.cond(space.reference_))
        if key=='full':
            partner='BS'if name=='LCD'else 'LCD'
            if name=='LCD':
                q=data(partner,mode)[0]
                result['transfer']=scores(model,space,svm,q).reshape(-1,6)
                del q
        else:
            result['held']=svm.decision_function(space.transform(c[iq])).reshape(-1,k)
            if mode=='real'and (key.startswith('p')or len(key)==2):
                for null in ['clock','disjoint']:
                    # Loaded once outside the solve if available, generated identically to data().
                    Cnull=data(name,null,test)[0]
                    result[null]=scores(model,space,svm,Cnull).reshape(-1,k)
                    del Cnull
        tmp=dest(key).with_suffix('.tmp')
        with tmp.open('wb')as record:np.savez(record,**result)
        with np.load(tmp)as record:
            for q in result:assert np.isfinite(record[q]).all()
        tmp.replace(dest(key))
        if j%10==0 or j<=1:print(name,mode,key,round(time.monotonic()-tic,2),round(t1-tic,2),
                                    round(time.monotonic()-start,1),len(notes),flush=True)
        del feat,c,model,space,svm
        gc.collect()
    print(name,mode,kind,'complete',round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='parity':parity()
    else:
        name=sys.argv[1]
        for mode in sys.argv[3:]:readout(name,mode,sys.argv[2])
