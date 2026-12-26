"""S388. Fixed robust aggregation and two conventional flash classifiers.
These analogues use 50-ms windows and common reference; they are not the
original online pipeline. No test block is dropped or attenuated by threshold.
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import linalg
from scipy.stats import rankdata,ttest_ind
from scipy.special import softmax
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from appliance_eeg import (collect,bins,flat,crossflash,regularized_direction,route,
                            candidate_models,hit,bits,interval,idx)
from first_order import BASE,LCD,tab

OUT=BASE/'s388out'


def linear_svm(x,y,b):
    # Analogous order: two-sample t tests, PCA, linear SVM.
    sel=ttest_ind(x[y],x[~y],axis=0,equal_var=True).pvalue<.01
    if not sel.any():sel[:]=True
    t=x[:,sel];m=t.mean(0)
    t=t-m
    d,u=linalg.eigh(t.T@t/len(t))
    assert d[-1]>0
    h=np.cumsum(d[::-1])/d.sum()
    n=min(len(d),np.searchsorted(h,.90,side='right')+1)
    p=u[:,-n:]/np.sqrt(d[-n:].mean())
    clf=LinearSVC(C=1.,class_weight='balanced',dual=False,random_state=388,max_iter=20000)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        clf.fit(t@p,y)
    return clf.decision_function((b[:,sel]-m)@p)


def oas_matrices(x):
    # Batch of n observations by time by channels.
    h=x-x.mean(axis=1,keepdims=True)
    n,t,k=h.shape
    C=np.swapaxes(h,-1,-2)@h/t
    mu=np.trace(C,axis1=1,axis2=2)/k
    if (mu<=0).any():raise ValueError('constant recording')
    a=np.mean(C**2,axis=(1,2))
    den=(t+1)*(a-mu*mu/k)
    rho=np.minimum(1,np.divide(a+mu*mu,den,out=np.ones_like(a),where=den>0))
    C*=(1-rho)[:,None,None]
    C[:,np.arange(k),np.arange(k)]+=(rho*mu)[:,None]
    return C


def spectral(C,op):
    v,U=np.linalg.eigh(C)
    if op=='log':
        if not (v>0).all():raise ValueError('non-positive covariance')
        a=np.log(v)
    elif op=='invroot_exp':a=np.exp(-v/2)
    else:raise ValueError(op)
    return (U*a[...,None,:])@np.swapaxes(U,-1,-2)


def spatial(x,y):
    # Regularized xDAWN-like generalized eigenvectors on training events only.
    # Templates are class conditional ERPs in the corresponding four channels.
    n,t,k=x.shape
    W=[];proto=[]
    p=x.reshape(-1,k)
    total=p.T@p/len(p)
    total+=np.eye(k)*(np.trace(total)/k)*.01
    for value in (False,True):
        e=x[y==value].mean(0)
        _,v=linalg.eigh(e.T@e/t,total)
        w=v[:,-4:]
        W.append(w)
        proto.append(e@w)
    return np.column_stack(W),np.column_stack(proto)


def xcov(x,model):
    W,p=model
    u=x@W
    v=np.broadcast_to(p,u.shape)
    return oas_matrices(np.concatenate([u,v],axis=-1))


def tangent(C,b):
    log=spectral(b@C@b.T,'log')
    i,j=np.triu_indices(log.shape[-1])
    return log[:,i,j]*np.where(i==j,1,np.sqrt(2.))


def xlda(x,y,b):
    w=spatial(x,y)
    A=xcov(x,w)
    # Common log-Euclidean mean, symmetric congruence, log, upper triangle.
    root=spectral(spectral(A,'log').mean(0),'invroot_exp')
    v=regularized_direction(tangent(A,root),y)
    return tangent(xcov(b,w),root)@v


def fit_eval(x,y,b,kind):
    if kind=='svm':f=linear_svm;shape=(-1,x.shape[-1]*x.shape[-2])
    elif kind=='xdawn':f=xlda;shape=(-1,*x.shape[-2:])
    else:raise ValueError(kind)
    z=f(x.reshape(shape),y.ravel(),b.reshape(shape))
    return z.reshape(b.shape[:2])


def all_preds(x,y,b,folds,kind):
    if kind=='oas':
        return crossflash(flat(x),y,flat(b),folds)
    z=np.empty_like(y,dtype=float)
    for f in np.unique(folds):
        tr=folds!=f
        z[~tr]=fit_eval(x[tr],y[tr],x[~tr],kind)
    return z,fit_eval(x,y,b,kind)


def ranks(z,scheme):
    if scheme=='pass_rank':
        a=z.reshape(len(z),-1,4)
    elif scheme=='block_rank':
        a=z
    elif scheme=='raw':
        return z
    else:raise ValueError(scheme)
    return rankdata(a,axis=-1).reshape(z.shape)


def evaluate(a,eq,y,yt,d,dq,method,info,log):
    results=[]
    k=4
    for scale in ('pass_rank','block_rank','raw'):
        for m in [1,10]:
            tr=a[:,:m*k]
            tst=eq[:,:m*k]
            x,s=route(ranks(tr,scale),d[:,:m*k],k)
            b,r=route(ranks(tst,scale),dq[:,:m*k],k)
            models,_,w=candidate_models(x,s,y,b,r,k)
            for mode in ['eeg','joint','sym_joint','zero_eeg']:
                pred=models[mode];p=softmax(pred,axis=1)
                c=hit(pred,yt)
                loss=bits(pred,yt)
                brier=np.sum((p-np.eye(k)[yt])**2,axis=1)
                results.append(dict(**info,method=method,scale=scale,passes=m,mode=mode,
                   top1=c.mean(),correct=c.sum(),logloss=loss.mean(),brier=brier.mean(),
                   maxloss=loss.max(),negative=int(w['weight_eeg']<0)))
                log['_'.join([method,scale,str(m),mode])]=pred
            if m==10:
                omitted=[]
                for j in range(10):
                    t=np.delete(eq.reshape(-1,10,k),j,1).reshape(len(eq),-1)
                    ids=np.delete(dq.reshape(-1,10,k),j,1).reshape(len(eq),-1)
                    u=route(ranks(t,scale),ids,k)[0].mean(1)
                    omitted.append(hit(u,yt))
                log[method+'_'+scale+'_omitted']=np.stack(omitted)
    return results


def run(g,kind):
    data=collect(g,['key','phase','person','flash','cue','digits'])
    x=bins(data.flash,'post')
    del data.flash
    rows=[]
    dest=OUT/g
    dest.mkdir(parents=True,exist_ok=True)
    people=sorted(set(data.person[data.phase=='Q']))
    for person in people:
        q=(data.phase=='Q')&(data.person==person)
        tr=(data.phase!='Q')&(data.person==person)
        fallback=not tr.any()
        if fallback:tr=data.phase!='Q'
        with np.load(BASE/'s378out'/g/('%02d.npz'%person)) as old:
            np.testing.assert_array_equal(data.key[q],old['key'])
            np.testing.assert_array_equal(data.cue[q],old['answer'])
            folds=old['folds']
            proof=old['flash']
        y=data.cue[tr];yt=data.cue[q]
        d=data.digits[tr];dq=data.digits[q]
        Y=d==y[:,None]
        a,b=all_preds(x[tr],Y,x[q],folds,kind)
        assert np.isfinite(a).all()and np.isfinite(b).all()
        if kind=='oas':np.testing.assert_allclose(b,proof,rtol=1.e-8,atol=1.e-7)
        log=dict(flash=b,cue=yt,key=data.key[q])
        info=dict(g=g,person=person,n=len(yt),calibration='pool'if fallback else 'own')
        rows.extend(evaluate(a,b,y,yt,d,dq,kind,info,log))
        np.savez_compressed(dest/('%02d-%s.npz'%(person,kind)),**log)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/(g+'-'+kind+'.csv'),index=False)
    print(g,kind,len(people),table[(table.passes==10)&(table.scale=='pass_rank')].groupby(
         'mode').top1.mean().round(4).to_dict(),flush=True)

def summarize():
    allm=('oas','svm','xdawn')
    d=pd.concat([pd.read_csv(OUT/(g+'-'+k+'.csv'))for g in LCD for k in allm],ignore_index=True)
    r=[]
    for g in LCD:
        for f in sorted((OUT/g).glob('*.npz')):
            person,kind=f.stem.split('-')
            with np.load(f) as z:
                for scale in ('raw','pass_rank','block_rank'):
                    q=z[kind+'_'+scale+'_omitted']
                    r.append(dict(g=g,person=int(person),method=kind,scale=scale,
                        first_removed=q[0].mean(),other_removed=q[1:].mean()))
    h=pd.DataFrame(r)
    acc=[];diff=[];control=[];loss=[]
    for g in list(LCD)+['LCD','calibrated']:
        a=d[d.g==g] if g in LCD else d[d.calibration=='own'] if g=='calibrated' else d
        for (m,s,n),q in a.groupby(['method','scale','passes']):
            tag=dict(g=g,method=m,scale=s,passes=n)
            vals=q.pivot(index=['g','person'],columns='mode',values='top1')
            draw=idx(g,vals.index.get_level_values('g'),seed=388)
            for key,u in q.groupby('mode'):
                acc.append(dict(**tag,model=key,people=len(vals),blocks=u.n.sum(),
                         brier=u.brier.mean(),loss_bits=u.logloss.mean(),negative_weight=u.negative.sum(),
                         **interval(vals[key].to_numpy(),draw)))
                if n==10 and g=='LCD':
                    loss.append(dict(**tag,model=key,mean=u.logloss.mean(),median=u.logloss.median(),
                           p90=u.logloss.quantile(.9),worst_person=u.logloss.max(),worst_block=u.maxloss.max()))
            for key in ['eeg','sym_joint','zero_eeg']:
                v=(vals.joint-vals[key]).to_numpy()
                diff.append(dict(**tag,contrast='joint_minus_'+key,win=(v>1.e-10).sum(),
                          tie=(abs(v)<=1.e-10).sum(),lose=(v< -1.e-10).sum(),**interval(v,draw)))
            if n==10:
                u=h[(h.method==m)&(h.scale==s)].set_index(['g','person']).loc[vals.index]
                control.append(dict(g=g,method=m,scale=s,people=len(vals),
                       first_removed=u.first_removed.mean(),other_removed=u.other_removed.mean(),
                       **interval((u.other_removed-u.first_removed).to_numpy(),draw)))
    for name,entries in [('commands',acc),('paired',diff),('omission',control),('loss',loss)]:tab(388,name,entries)


if __name__=='__main__':
    if sys.argv[1]=='summary':summarize()
    else:
        for g in sys.argv[2:]:run(g,sys.argv[1])
