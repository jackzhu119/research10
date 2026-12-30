"""S671. Refit standard EEG-only pipelines with the exact frozen partitions."""
import os,sys,time,warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from flash_lda import moments,head,margin
from benchmark_plan import (BASE,ROOT,IDS,ARMS,tab,digest,verify_splits,save,splits,features)

MODEL=BASE/'s671fits'
KINDS=['oas','xdawn']


def replay(x,flt,erp,base,w,b):
    """Independent OAS/tangent implementation. No estimator objects needed."""
    x=np.concatenate([np.broadcast_to(erp,(len(x),*erp.shape)),flt@x],axis=1)
    x=x-x.mean(-1,keepdims=True)
    n=x.shape[-1]
    c=(x@x.transpose(0,2,1))/n
    d=c.shape[1]
    mu=c.trace(axis1=1,axis2=2)/d
    a=np.mean(c*c,axis=(1,2))
    den=(n+1)*(a-mu**2/d)
    shrink=np.minimum(1.,np.divide(a+mu**2,den,out=np.ones_like(den),where=den>0))
    c=(1-shrink[:,None,None])*c+(shrink*mu)[:,None,None]*np.eye(d)
    e,u=np.linalg.eigh(base)
    root=(u/e**.5)@u.T
    a=root@c@root
    e,u=np.linalg.eigh((a+a.transpose(0,2,1))/2)
    z=(u*np.log(e[:,None,:]))@u.transpose(0,2,1)
    j,k=np.triu_indices(d)
    tangent=z[:,j,k]*np.where(j==k,1,np.sqrt(2.))
    return tangent@w+b


def learn(x,y,test):
    from pyriemann.estimation import XdawnCovariances
    from pyriemann.tangentspace import TangentSpace
    import pyriemann,sklearn
    assert pyriemann.__version__=='0.12'
    aux=head(moments(x.reshape(len(x),-1),y))
    oas=margin(aux,test.reshape(len(test),-1))
    xd=XdawnCovariances(nfilter=2,applyfilters=True,estimator='oas',xdawn_estimator='oas')
    tangent=TangentSpace(metric='riemann',tsupdate=False)
    lr=LogisticRegression(C=1.,max_iter=1000)
    with warnings.catch_warnings(record=True)as notices:
        warnings.simplefilter('always')
        train=xd.fit_transform(x,y)
        high=tangent.fit_transform(train)
        lr.fit(high,y)
        z=tangent.transform(xd.transform(test))
        u=lr.decision_function(z)
    assert np.array_equal(lr.classes_,[0,1])
    bad=sum(issubclass(t.category,ConvergenceWarning)for t in notices)
    warn=sorted(set((t.category.__name__,str(t.message)[:109])for t in notices))
    state=dict(flt=xd.Xd_.filters_,erp=xd.P_,base=tangent.reference_,w=lr.coef_[0],b=lr.intercept_[0])
    for j in (0,1):
        np.testing.assert_allclose(xd.P_[2*j:2*j+2],state['flt'][2*j:2*j+2]@x[y==j].mean(0),rtol=0,atol=1.e-10)
    v=replay(test,**state)
    err=np.max(abs(u-v))
    flips=int(np.count_nonzero((u>0)!=(v>0)))
    assert err<1.e-6 and not flips and np.isfinite(u).all()and np.isfinite(oas).all()
    return dict(scores=np.stack([oas,u]),error=err,flips=flips,**state,aux=aux[0],offset=aux[1],
          steps=int(lr.n_iter_[0]),convergence=bad,warnings=len(notices),descriptions=np.asarray(warn,dtype=str),
          sklearn=sklearn.__version__,pyriemann=pyriemann.__version__)


def files(i,k,j):
    return MODEL/f'p{i:02d}'/f'{k}-{j}.npz'


def predict(i):
    _,v,h,y,raw,g=features(i)
    x=v['x'].reshape(-1,8,16)
    assert x.shape==(len(y),8,16)and np.all(x[:,:,0]==0.)
    for k,f in splits(i).items():
        for j in range(5):
            p=files(i,k,j)
            te=np.flatnonzero(f==j)
            t0=time.monotonic()
            if p.exists():
                with np.load(p)as a:
                    np.testing.assert_array_equal(a['test'],te)
                    assert a['scores'].shape==(2,len(te))
                continue
            fit=learn(x[f!=j],y[f!=j],x[te])
            save(p,test=te,models=KINDS,**fit)
            print(i,k,j,round(time.monotonic()-t0,2),len(te),fit['steps'],fit['error'],fit['warnings'],flush=True)
    return i


def seal():
    verify_splits()
    rows=[];d=[]
    for i in IDS:
        _,v,_,y,_,_=features(i)
        x=v['x'].reshape(-1,8,16)
        for k,f in splits(i).items():
            for j in range(5):
                p=files(i,k,j)
                with np.load(p)as z:
                    ix=np.flatnonzero(f==j)
                    np.testing.assert_array_equal(z['test'],ix)
                    state={name:z[name]for name in ['flt','erp','base','w','b']}
                    ref=replay(x[ix],**state)
                    a=x[ix].reshape(len(ix),-1)@z['aux']+z['offset']
                    np.testing.assert_allclose([a,ref],z['scores'],atol=1.e-6,rtol=0.)
                    rows.append(dict(mode=k,fits=1,events=len(ix),max_iter=int(z['steps']),convergence=int(z['convergence']),
                        alerts=int(z['warnings']),max_replay=z['error'].item(),flips=int(z['flips'])))
                    if z['warnings']:print('warnings',z['descriptions'][:3])
                d.append(p)
    assert len(d)==170
    tab(671,'seal',[digest(d)])
    t=pd.DataFrame(rows)
    tab(671,'verify',t.groupby('mode').agg({j:'max'if j.startswith('max_')else'sum'for j in t if j!='mode'}).reset_index())


if __name__=='__main__':
    if sys.argv[1]=='fit':
        verify_splits()
        with ProcessPoolExecutor(int(sys.argv[2]))as ex:list(ex.map(predict,IDS))
    elif sys.argv[1]=='seal':seal()
    elif sys.argv[1]=='pilot':
        # Pilot is never in the held cohort.
        _,v,_,y,_,_=features(1)
        x=v['x'].reshape(-1,8,16)[:3000]
        a=learn(x[:2400],y[:2400],x[2400:])
        print(a['scores'].shape,a['error'],a['flips'],a['descriptions'][:3])
    else:raise ValueError()
