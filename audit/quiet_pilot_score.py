"""S720. Joint paired resampling of each study including the original donors.
Predictions for the main comparison were already sealed before scoring.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.special import expit
from quiet_pilot_lock import (BASE,qt,tab,save,train,MODELS,subset,fit,records,path,
                              verify,rates,RAW,GROUPS)
from quiet_risk import brier
from impact_value import stats,finish

OUT=BASE/'s720score'
N=10000
METHODS=['labelled','quiet','joint']


def optimize(x,y,w):
    """Batched Newton, row space minimum norm on deficient resamples."""
    x=x.reshape(-1,x.shape[-1])
    y=y.ravel()
    w=w.repeat(2,axis=1).astype(float)
    theta=np.zeros((len(w),x.shape[1]))
    for step in range(45):
        p=expit(theta@x.T)
        grad=(w*(y-p))@x
        if abs(grad).max()<1e-10:return theta
        info=(x.T[None]*(w*p*(1.-p))[:,None,:])@x
        ok=np.linalg.eigvalsh(info)[:,0]>1.e-10
        if ok.any():theta[ok]+=np.linalg.solve(info[ok],grad[ok,:,None])[:,:,0]
        if (~ok).any():theta[~ok]+=(np.linalg.pinv(info[~ok],hermitian=True)@grad[~ok,:,None])[:,:,0]
    raise ValueError('Unstable resample')


def samples():
    rng=np.random.default_rng(720)
    out={}
    for g in GROUPS:
        n=len(qt.study(g))
        out[g]=np.vstack([np.ones(n,int),rng.multinomial(n,np.full(n,1/n),N)])
    return out


def target(g,h):
    d=[];e=[];pred=[];cue=[];err=[];trials=[];no_both=0
    for k,t,q,y,p in records(g,h):
        with np.load(path(g,h,k))as s:
            np.testing.assert_array_equal(s['models'],list(MODELS))
            pred.append(s['probability'])
        d.append(t);e.append(rates(y,p))
        cue.append(y[0]);err.append(int(p[0]!=y[0]));trials.append(len(y))
        no_both+=int(abs(t[0,4])==1)
    return np.stack(d),np.stack(e),np.stack(pred),np.array(cue),np.array(err),sum(trials),no_both


def score(key):
    g,h=key;x,y,q=train(g,h);d,e,p,c,r,t,miss=target(g,h)
    meta=dict(panel=g,head=h,people=len(d),suffix_events=t,one_cue_pilots=miss)
    rows=[];loss={};draws={};w=samples()
    donor=np.concatenate([w[u]for u in qt.donors(g)],axis=1)
    residual=e[:,None,:]-p
    common=residual.mean(2)**2
    asym=((residual[:,:,0]-residual[:,:,1])/2.)**2
    within=(e*(1-e)).mean(-1)
    for j,name in enumerate(MODELS):
        prob=p[:,j]
        a=brier(prob,e).mean(1)
        np.testing.assert_allclose(a,common[:,j]+asym[:,j]+within,atol=1e-13,rtol=0)
        loss[name]=a
        first=brier(prob[np.arange(len(r)),c],r)
        rows.append(dict(**meta,model=name,brier=a.mean(),first=first.mean(),
                         mean_level=common[:,j].mean(),asymmetry=asym[:,j].mean(),within=within.mean(),
                         left_mean=prob[:,0].mean(),right_mean=prob[:,1].mean(),
                         left_error=e[:,0].mean(),right_error=e[:,1].mean()))
        if name not in METHODS:continue
        beta=np.vstack([optimize(subset(x,name),y,z)for z in np.array_split(donor,51)])
        for i in [0,1,17,N]:
            ix=np.repeat(np.arange(len(x)),donor[i])
            np.testing.assert_allclose(beta[i],fit(x[ix],y[ix],name),rtol=0,atol=1e-8)
        f=expit(beta@subset(d,name).reshape(-1,beta.shape[1]).T).reshape(len(beta),len(d),2)
        np.testing.assert_allclose(f[0],prob,rtol=0,atol=1e-10)
        l=brier(f,e).mean(2)
        draws[name]=(l*w[g]).sum(1)/len(d)
        np.testing.assert_allclose(draws[name][0],a.mean(),atol=1e-11)
    save(OUT/f'{g}-{h}.npz',error=e,prob=p,models=list(MODELS),loss=np.array(list(loss.values())),
         bootstrap=np.array([draws[m]for m in METHODS]),joint_models=METHODS)
    return rows,loss,draws


def main():
    verify();qt.check()
    with ProcessPoolExecutor(max_workers=3)as pool:
        out=dict(zip(RAW,pool.map(score,RAW)))
    tab(720,'by_head',[r for rows,_,_ in out.values()for r in rows])
    rows=[]
    for g in GROUPS:
        systems=[v for (i,h),v in out.items()if i==g]
        loss={m:np.mean([a[m]for _,a,_ in systems],axis=0)for m in MODELS}
        draw={m:np.mean([a[m]for _,_,a in systems],axis=0)for m in METHODS}
        for m in METHODS[1:]:
            z=loss['labelled']-loss[m]
            b=(draw['labelled']-draw[m])[1:]
            lo,hi=np.quantile(b,[.025,.975])
            rows.append(dict(panel=g,model=m,**stats(z,720),donor_lo=lo,donor_hi=hi,
                             **{k:a.mean()for k,a in loss.items()}))
    finish(720,rows)
    print('Completed',len(rows),'tests,',N,'joint resamples per panel')


if __name__=='__main__':main()
