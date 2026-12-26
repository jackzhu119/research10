"""S411. Test a fixed estimator against identical relabeled contaminant samples.

All output probabilities and nuisance draws are held in the private analysis area.
No access to test labels by the contamination generator or the fitted predictor.
"""
import itertools,sys,time,warnings
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from first_order import BASE,LCD,tab
from held_appliance import pool,data,moments,project,maps,chunks,TangentSpace,SVC,OUT as CHECK
from transfer_panel import lag,OUT as REF
from access_partition import OUT as PARAM
from bag_boundary import aggregate,preprocess
from noise_pretraining import features,newton
from appliance_eeg import center,hit,bits,idx,interval

OUT=BASE/'s411out'


def filename(name,i):
    return OUT/(name+'-head-'+str(i)+'.npz')


def save(path,**d):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb')as a:np.savez_compressed(a,**d)
    tmp.replace(path)


def restore(name,i):
    with np.load(filename(name,i))as q:a=dict(q)
    model=SimpleNamespace(Xd_=SimpleNamespace(filters_=a['filters']),P_=a['patterns'])
    space=TangentSpace(metric='riemann')
    space.reference_=a['reference']
    def svm(x):
        t=space.transform(maps(model,x.reshape(-1,400,31).transpose(0,2,1)))
        return ((t@a['coef'])+a['intercept']).reshape(len(x),-1)
    def scorer(raw,refsignal=None):
        assert raw.ndim==4 and raw.shape[2:]==(400,31)
        s=svm(raw)
        f=np.stack([features(x)[0]for x in raw])
        b=f@a['params'][1:]
        code={'svm':s,'lag':f@a['alone'],'joint':center(s)*a['params'][0]+b}
        if refsignal is not None:code['fixed_svm']=refsignal+b
        return code
    return scorer


def train(name):
    OUT.mkdir(exist_ok=True)
    if all(filename(name,i).exists()for i in range(5)):return
    X,y,p,fold,k=data(name,'real')
    G,mu=moments(X)
    fr,pp,yq,b=pool(name)
    assert np.array_equal(pp,p)and np.array_equal(b,fold)
    F=lag(name,'real')['empirical']
    with np.load(REF/('group-'+name+'-real-real.npz'))as a:target=dict(a)
    for i in range(5):
        if filename(name,i).exists():continue
        tr=np.flatnonzero(fold!=i);test=np.flatnonzero(fold==i)
        assert not set(p[tr])&set(p[test])
        it=chunks(tr,k);iq=chunks(test,k)
        model=project(X,G,mu,y,it)
        c=maps(model,X)
        with warnings.catch_warnings(record=True)as w:
            space=TangentSpace(metric='riemann')
            feat=space.fit_transform(c[it])
        assert all('converge'in str(u.message) or 'iterations'in str(u.message)for u in w)
        svm=SVC(kernel='linear',C=1.,cache_size=400).fit(feat,y[it])
        assert svm.fit_status_==0
        with np.load(CHECK/(name+'-real-g'+str(i)+'.npz'))as z:
            assert np.array_equal(test,z['held_indices'])
            S=svm.decision_function(space.transform(c[iq])).reshape(len(test),k)
            assert np.allclose(S,z['held'],atol=1e-8,rtol=1e-8)
        scale=np.sqrt(np.mean(F[tr]**2,axis=(0,1)))
        alone=newton(F[tr]/scale,yq[tr])/scale
        with np.load(PARAM/(name+'_params.npz'))as z:params=z['empirical'+str(i)]
        save(filename(name,i),filters=model.Xd_.filters_,patterns=model.P_,reference=space.reference_,
             coef=svm.coef_[0],intercept=svm.intercept_[0],alone=alone,params=params)
        try:
            recon=restore(name,i)(X[iq].reshape(len(test),k,31,400).transpose(0,1,3,2))
            diff={}
            for field,tag in [('svm','svm'),('lag','empirical'),('joint','joint_empirical')]:
                delta=abs(recon[field]-target[tag][test]).max()
                diff[field]=delta
                assert delta<1.e-6,delta
                assert np.array_equal(hit(recon[field],yq[test]),hit(target[tag][test],yq[test]))
            save(OUT/(name+'-check-'+str(i)+'.npz'),**diff)
        except BaseException:
            filename(name,i).unlink()
            raise
        print('verified',name,i,sorted(round(v,12)for v in diff.values()),flush=True)


def norm(x):
    return np.sqrt(np.mean(x*x,axis=(-3,-2,-1),keepdims=True))


def nuisance(f,index,variant):
    k=f.k
    rng=np.random.default_rng([41100,k,int(index),{'clock':0,'independent':1,'colored':2}[variant]])
    if variant=='independent':u=rng.normal(size=(k,400,31))
    else:
        t=np.array(f.ticks)-f.ticks[0]
        x=rng.normal(size=(t[-1]+400,31))
        if variant=='colored':
            x[1:]*=np.sqrt(1-.95**2)
            x=lfilter([1],[1,-.95],x,axis=0)
        u=aggregate(x,t,np.array(f.digits)-1)
    v=preprocess(u)
    return v/norm(v)


def run(name,mode):
    frames,p,y,fold=pool(name)
    k=frames[0].k
    D={'clock':[1.,.5,2.],'independent':[1.],'colored':[1.],'full':[1.],'transport':[0.]}
    scales=D[mode]
    perm=np.stack([np.roll(np.arange(k),j)for j in range(k)])
    if mode=='full':
        assert k==4
        perm=np.array(list(itertools.permutations(range(k))))
    if mode!='transport':
        assert np.array_equal(perm[0],np.arange(k))
        assert all(np.all(np.bincount(perm[:,i],minlength=k)==len(perm)//k)for i in range(k))
    with np.load(REF/('group-'+name+'-real-real.npz'))as a:ref=a['remove_empirical']
    if mode=='transport':
        with np.load(BASE/'s409derived'/(name+'_real.npz'))as a:valid=a['valid']
    elif mode=='full':
        valid=np.zeros(len(p),bool)
        valid[np.unique(p,return_index=True)[1]]=True
    else:valid=np.ones(len(p),bool)
    for i in range(5):
        path=OUT/(name+'-'+mode+'-'+str(i)+'.npz')
        if path.exists():continue
        scorer=restore(name,i)
        test=np.flatnonzero((fold==i)&valid)
        start=time.monotonic()
        result={}
        for dose in scales:
            store={}
            step=max(1,48//len(perm))
            repeat=1 if mode=='transport'else len(perm)
            for b in range(0,len(test),step):
                q=test[b:b+step]
                if mode=='transport':
                    arr=[]
                    for j in q:
                        f=frames[j]
                        with np.load(BASE/'s409features'/f.g/(f.stream+'.npz'))as a:arr.append(preprocess(a['transformed']))
                    mixed=np.stack(arr)[:,None]
                else:
                    real=data(name,'real',q)[0].reshape(len(q),k,31,400).transpose(0,1,3,2)
                    u=np.stack([nuisance(frames[j],j,'clock'if mode=='full'else mode)for j in q])
                    assert max(abs(norm(a)-1.).max()for a in (real,u))<1.e-12
                    all_u=u[:,perm]
                    assert np.max(np.abs(norm(all_u)-1.))<1e-12
                    mixed=real[:,None]+dose*all_u
                scale=norm(mixed)
                x=(mixed/scale).reshape(-1,k,400,31)
                pred=scorer(x,np.repeat(ref[q],repeat,axis=0))
                for key,v in pred.items():store.setdefault(key,[]).append(v.reshape(len(q),repeat,k))
                store.setdefault('rms',[]).append(scale.reshape(len(q),repeat))
            for key,rows in store.items():result[key+'_'+str(dose)]=np.concatenate(rows)
        assert all(np.isfinite(v).all()for v in result.values())
        save(path,test=test,**result)
        print(name,mode,i,len(test),round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    name=sys.argv[1]
    train(name)
    for tag in sys.argv[2:]:run(name,tag)
