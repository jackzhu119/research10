"""S244. Audio-indexed landmark forecasts. Scores never select a window.
The retrospective onset index is used only in training folds and grading.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.special import expit,log_softmax
from scipy.optimize import minimize
from native_clock import CLOCK,NAMES
from thapa_native import indices,ROOT
from thapa_audit import trials
from thapa_classify import lda,features
from thapa_history import streamed
from sensor_increment import folds,prepare,history,GRP
from choice_bets import ranks
from choice_logit import fit,logp

BINS=len(CLOCK)
MODS=['Q','A','K','C','V']
METHODS=['H','HQ','HA','HQA','HQAK','HQAKC','HQAKV','HC']
def batch_meta(base):
    d=base/'s243'
    a=pd.concat([pd.read_csv(p) for p in sorted(d.glob('Thapa-MAT-*.csv'))],ignore_index=True)
    assert len(a)==49 and a.stem.nunique()==49
    return a.sort_values('stem')
def verified_open(base,row,name):
    p=base/'s243'/(row.stem+'-'+name+'.npz')
    with open(p,'rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==getattr(row,name)
    data=dict(np.load(p))
    np.testing.assert_equal(data['channels'],NAMES)
    assert int(data['fs'])==row.fs
    return data

def data(base):
    t=trials(base)
    u=streamed(t)[0].reset_index(names='native')
    out=np.empty((len(u),BINS,len(NAMES),6),dtype=float)
    count=0
    for row in batch_meta(base).itertuples():
        a=verified_open(base,row,'audio')
        np.testing.assert_equal(CLOCK,a['clock'])
        s=t[(t.person==row.person)&(t.day==row.day)]
        sel=s.valid.to_numpy();n=sel.sum()
        assert row.slots==len(s)
        for k in ['cue','trial','run']:np.testing.assert_equal(a[k],s[k].to_numpy())
        np.testing.assert_equal(u.native.values[count:count+n],s.index.values[sel])
        out[count:count+n]=features(a['mu'][sel],a['power'][sel])
        count+=n
    assert count==len(u) and np.isfinite(out).all()
    return u,out

def onset(u):
    q=(u.move.to_numpy()-u.cue.to_numpy())*2/u.fs.to_numpy()
    assert np.all((q>=0)&(q<BINS))
    return np.floor(q).astype(int)

def sensor(x,name):
    if name=='K':ch=GRP['Q']+GRP['A']
    else:ch=GRP['C' if name=='V' else name]
    a=x[:,:,indices(NAMES,ch)]
    if name=='V':return np.ascontiguousarray(a[...,-1])
    return np.ascontiguousarray(a.reshape(len(a),BINS,-1))

def earlier(x,k):
    """Lag the measurements, not the exposure pattern. No wrap-around."""
    if k<0 or k>=BINS:raise ValueError
    if k==0:return x
    out=np.full_like(x,np.nan)
    out[:,k:]=x[:,:-k]
    return out

def run_scores(train,events,mark,test,lag):
    """No held event or label arguments. Produce all positions without stopping."""
    if lag>=BINS:raise ValueError
    t=earlier(train,lag);b=earlier(test,lag)
    r,i=np.nonzero((np.arange(BINS)>=lag)&(np.arange(BINS)[None,:]<=events[:,None]))
    in_bin=(events[r]==i)
    z=b[:,lag:].reshape(-1,b.shape[-1])
    assert np.isfinite(z).all()
    def model(a,y,c):
        missing=len(np.unique(y))!=c
        v=np.zeros((len(z),c)) if missing else lda(a,y,z,c=c)
        out=np.zeros((len(test),BINS,c))
        out[:,lag:]=v.reshape(len(test),BINS-lag,c)
        return out,missing
    time,no_t=model(t[r,i],in_bin.astype(int),2)
    target,no_mark=model(t[r[in_bin],i[in_bin]],mark[r[in_bin]],4)
    eventual,no_risk=model(t[r,i],mark[r],4)
    return (expit(time[:,:,1]-time[:,:,0])-.5,ranks(target),ranks(eventual)),(no_t,no_mark,no_risk)

def base_learning(u,x,k):
    yy=u.y.to_numpy(int)
    tasks=[np.full((len(u),BINS,len(MODS)),np.nan),*[np.full((len(u),BINS,4,len(MODS)),np.nan)for j in range(2)]]
    flags=[];idx=list(folds(u))
    for j,name in enumerate(MODS):
        v=sensor(x,name)
        for tr,te in idx:
            q,f=run_scores(v[tr],onset(u.iloc[tr]),yy[tr],v[te],k)
            for a,b in zip(tasks,q):a[...,j][te]=b
            flags.append(dict(sensor=name,train=len(tr),test=len(te),lag=k,missing_time=f[0],missing_mark=f[1],missing_risk=f[2],
                split='train'if u.day.iloc[te[0]]==1 else 'held'))
    assert all(np.isfinite(a).all()for a in tasks)
    return tasks,pd.DataFrame(flags)

def logistic(x,y):
    def fn(w):
        z=x@w
        return np.logaddexp(0,(1-2*y)*z).sum()+.5*(w@w),w+(expit(z)-y)@x
    r=minimize(fn,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,
               options=dict(ftol=2e-14,gtol=1e-8,maxiter=800,maxls=60,maxcor=30))
    gap=(r.jac@r.jac)*.5/len(x)
    if not np.isfinite(gap) or gap>1e-7:raise ArithmeticError((r.message,gap))
    return r.x,gap

def fit_one(u,h,signals,train,test,group,method):
    """Use only the training mask. All held positions get forecasts."""
    y=u.y.to_numpy(int)[train]
    events=onset(u.iloc[train])
    r,i=np.nonzero(np.arange(BINS)[None,:]<=events[:,None])
    if group=='mark':
        r=np.arange(len(events));i=events
    tr=train[r]
    cols=[MODS.index(g)for g in method[1:]]
    a=signals[tr,i][...,cols]
    b=signals[test][...,cols]
    if group=='time':
        def static(k):
            return np.column_stack([np.eye(5)[u.previous.to_numpy()[k]+1],u.trial.to_numpy()[k]/30])
        z=np.concatenate([np.eye(BINS)[i],static(tr),a],axis=-1)
        w,gap=logistic(z,(events[r]==i).astype(float))
        const=static(test)@w[BINS:BINS+6]
        pred=const[:,None]+w[:BINS]+b@w[BINS+6:]
        return log_softmax(np.stack([np.zeros_like(pred),pred],-1),axis=-1),gap
    z=np.concatenate([h[tr],a],axis=-1)
    w,gap=fit(z,y[r])
    pred=(h[test]@w[:h.shape[-1]])[:,None,:]+b@w[h.shape[-1]:]
    return log_softmax(pred,axis=-1),gap

def calibrate(u,signals):
    h=history(u)
    parts=list(prepare(u,None))
    index=np.flatnonzero(u.day.to_numpy()>1)
    rows=[];predicted={}
    for task,inputs,c in zip(['time','mark','risk'],signals,[2,4,4]):
        result=np.full((len(index),BINS,len(METHODS),c),np.nan)
        for j,m in enumerate(METHODS):
            for pid,train,test in parts:
                p,bound=fit_one(u,h,inputs,train,test,task,m)
                result[np.searchsorted(index,test),:,j]=p
                rows.append(dict(task=task,method=m,person=pid,gap=bound,n=len(train)))
        assert np.isfinite(result).all()
        np.testing.assert_allclose(np.exp(result).sum(-1),1,rtol=1e-12,atol=1e-12)
        predicted[task]=result
    return predicted,pd.DataFrame(rows)

def log_mass(time,mark):
    """Mass on every candidate event and target, plus the remaining tail.
    At t no future signal can affect a probability already issued. A path can
    be scored even if post-event extensions are entirely uninformative.
    """
    previous=np.zeros_like(time[...,0])
    previous[:,1:]=np.cumsum(time[:,:-1,:,0],axis=1)
    out=(previous+time[...,1])[...,None]+mark
    tail=time[...,0].sum(1)
    np.testing.assert_allclose(np.exp(out).sum((1,3))+np.exp(tail),1.,rtol=1e-12,atol=1e-12)
    return out,tail
