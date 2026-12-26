"""S378. Distinguish anonymous EEG, ID routing, order coordinates and cue truth."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from scipy.stats import rankdata
from first_order import LCD,BASE,tab

OUT=BASE/'s378out'


def collect(g,columns,stage='s376features'):
    val={k:[] for k in columns}
    for f in sorted((BASE/stage/g).glob('*.npz')):
        with np.load(f,allow_pickle=False) as a:
            if 'key' not in a:continue
            for k in val:val[k].append(a[k])
    return SimpleNamespace(**{k:np.concatenate(v) for k,v in val.items()})


def center(z):
    return z-z.mean(-1,keepdims=True)


def bins(raw,kind):
    """Robust amplitude unit estimated within block, ignoring identities/order.
    Prefixes are offline summaries. Primary scaling is shared by the whole block.
    """
    if kind=='post':
        v=raw[...,10:22,:];base=raw[...,6:10,:]
    elif kind=='pre':
        v=raw[...,4:10,:];base=raw[...,0:4,:]
    else:raise ValueError(kind)
    x=center(v.astype(np.float64)-base.mean(-2,dtype=np.float64,keepdims=True))
    d=np.abs(np.diff(x,axis=-2)).reshape(len(x),-1)
    s=np.median(d,axis=1)
    assert np.isfinite(x).all() and (s>0).all()
    return x/s.reshape((-1,)+(1,)*(x.ndim-1))


def flat(a):
    return a.reshape(*a.shape[:-2],-1)


def regularized_direction(x,y):
    """OAS covariance for within-class residuals, equal weighting per event."""
    m=x.reshape(-1,x.shape[-1])
    y=np.asarray(y,bool).ravel()
    if not 0<y.sum()<len(y):raise ValueError('two classes needed')
    n,k=m.shape
    mu=np.stack([m[~y].mean(0),m[y].mean(0)])
    a=m-mu[y.astype(np.int8)]
    C=(a.T@a)/n
    tr=np.trace(C)/k
    A=np.mean(C**2)
    den=(n+1)*(A-tr**2/k)
    rho=min((A+tr**2)/den,1) if den>0 else 1.
    C*=1-rho
    C.flat[::k+1]+=rho*tr
    w=linalg.solve(C,mu[1]-mu[0],assume_a='pos')
    return w


def event_logits(x,y,xq):
    w=regularized_direction(x,y)
    return xq@w


def direct(x,y,xq,k=4):
    """Ordinary primal ridge. One row per instruction. No identity lookup."""
    x=x.reshape(len(x),-1); xq=xq.reshape(len(xq),-1)
    mu=x.mean(0)
    A=x-mu
    scale=(A*A).sum()/len(A)
    y=np.eye(k)[y]
    intercept=y.mean(0)
    z=y-intercept
    assert scale>0
    if len(A)<=A.shape[1]:
        C=A@A.T
        C.flat[::len(C)+1]+=scale
        w=A.T@linalg.solve(C,z,assume_a='pos')
    else:
        C=A.T@A
        C.flat[::len(C)+1]+=scale
        w=linalg.solve(C,A.T@z,assume_a='pos')
    return (xq-mu)@w+intercept


def route(logits,digits,k):
    """Return candidate evidence per pass. Requires exactly one event per ID."""
    s=digits.reshape(len(digits),-1,k)
    z=logits.reshape(s.shape)
    invert=np.argsort(s,axis=-1)
    if not np.all(np.take_along_axis(s,invert,-1)==np.arange(k)):raise ValueError('invalid pass')
    return np.take_along_axis(z,invert,axis=-1),invert


def fit_logit(x,y):
    n,k,d=x.shape
    a=x.reshape(n*k,d)
    true=x[np.arange(n),y].sum(axis=0)
    def fg(w):
        u=(a@w).reshape(n,k)
        obj=logsumexp(u,axis=1).sum()-true@w+0.5*(w@w)
        grad=softmax(u,axis=1).ravel()@a-true+w
        return obj,grad
    q=minimize(fg,np.zeros(d),jac=True,method='L-BFGS-B',options={'ftol':1e-13,'gtol':1e-8,'maxiter':400})
    if not q.success and np.linalg.norm(q.jac)>1e-4:raise ArithmeticError(q.message)
    return q.x


def auc(y,score):
    y=y.ravel().astype(bool)
    rank=rankdata(score.ravel())
    a=y.sum();b=len(y)-a
    return (rank[y].sum()-a*(a+1)/2)/(a*b)


def hit(q,y):
    ties=np.isclose(q,q.max(axis=1,keepdims=True),rtol=0,atol=1e-10)
    return (ties/ties.sum(axis=1,keepdims=True))[np.arange(len(q)),y]


def bits(q,y):
    return (logsumexp(q,axis=1)-q[np.arange(len(q)),y])/np.log(2.)


def design(slots,k):
    return np.eye(k)[slots].transpose(0,2,1,3).reshape(len(slots),k,-1)


def candidate_models(e,slot,labels,eq,qs,k):
    """e,eq are calibrated OUT-OF-FOLD and TEST activation per candidate per pass.
    Uniform cyclic origin integration acts only on the reported slot variables.
    """
    z=center(e.mean(1)); unit=np.sqrt(np.mean(z*z))
    assert unit>0
    z=z[...,None]/unit
    test=center(eq.mean(1))[...,None]/unit
    a=design(slot,k);b=design(qs,k)
    order=fit_logit(a,labels)
    joint=fit_logit(np.concatenate([a,z],axis=2),labels)
    eeg=fit_logit(z,labels)
    evidence=joint[-1]*test[:,:,0]
    schedule=b@joint[:-1]
    m=slot.shape[1]
    expected=joint[:-1].reshape(m,k).mean(1).sum()
    cyc=np.stack([design((qs+j)%k,k)@joint[:-1] for j in range(k)])
    assert np.allclose(cyc.mean(0),expected,atol=1e-9)
    shuffled=cyc+evidence
    return dict(eeg=test[:,:,0]*eeg[0],order=b@order,joint=evidence+schedule,
                zero_eeg=schedule,sym_joint=evidence+expected,
                wrong_order=shuffled[1],sym_order=np.zeros_like(schedule)),shuffled,dict(
                rms=unit,weight_eeg=joint[-1],eeg_only=eeg[0],
                slot_l2=np.linalg.norm(joint[:-1]),first_l2=np.linalg.norm(joint[:k]),
                tail_l2=np.linalg.norm(joint[k:-1]))


def crossflash(X,Y,Xq,folds):
    out=np.empty(Y.shape,float)
    for j in np.unique(folds):
        out[folds==j]=event_logits(X[folds!=j],Y[folds!=j],X[folds==j])
    return out,event_logits(X,Y,Xq)


def fit_subject(g,person,raw,x,pre,instr,rng):
    k=4
    own=(raw.person==person)
    q=own&(raw.phase=='Q')
    tr=own&(raw.phase!='Q')
    fallback=not tr.any()
    if fallback:tr=raw.phase!='Q'
    if not q.any() or not tr.any():raise ValueError('missing phase')
    y=raw.cue[tr];yt=raw.cue[q]
    d=raw.digits[tr];dq=raw.digits[q]
    Y=d==y[:,None];Yq=dq==yt[:,None]
    assert np.all(Y.sum(1)==10) and np.all(Yq.sum(1)==10)
    # No test labels used for any fit, scale or calibration.
    if fallback:
        # All data from each donor stay together in cross-fitting.
        _,groups=np.unique(raw.person[tr],return_inverse=True)
        folds=groups%5
    else:
        folds=rng.permutation(len(y))%5
    z,zq=crossflash(x[tr],Y,x[q],folds)
    zp=event_logits(pre[tr],Y,pre[q])
    a,pos=route(z,d,k)
    aq,pq=route(zq,dq,k)
    early,_=route(zp,dq,k)
    meta=dict(g=g,person=person,calibration='pool' if fallback else 'own',n_train=len(y),n=len(yt))
    metrics=[];weights=[];predictions={}
    def record(name,m,r,calibrated=False,rows=None):
        c=hit(r,yt) if rows is None else rows
        ba=np.mean([c[yt==j].mean()for j in np.unique(yt)])
        metrics.append({**meta,'model':name,'passes':m,'correct':c.sum(),'accuracy':c.mean(),
                        'balanced':ba,'loss_bits':bits(r,yt).mean() if calibrated else np.nan})
        predictions[name+'_'+str(m)]=r
    # Raw evidence uses the positive convention regardless of fitted sign.
    for m in range(1,11):
        model,cyc,w=candidate_models(a[:,:m],pos[:,:m],y,aq[:,:m],pq[:,:m],k)
        for key,r in model.items():record(key,m,r,calibrated=True)
        record('eeg_raw',m,aq[:,:m].mean(1))
        record('pre_routed',m,early[:,:m].mean(1))
        record('cyclic_average',m,cyc.mean(0),rows=np.stack([hit(t,yt)for t in cyc]).mean(0))
        weights.append({**meta,'passes':m,**w})
    for m in range(10):
        record('omit_'+str(m+1),9,np.delete(aq,m,axis=1).mean(1))
    record('prior',0,np.broadcast_to(np.bincount(y,minlength=k),(len(yt),k)))
    record('first_id',1,np.eye(k)[dq[:,0]])
    record('pre_first',1,direct(pre[tr,0],y,pre[q,0]))
    record('instruction',0,direct(instr[tr],y,instr[q]))
    record('eeg_first',1,direct(x[tr,0],y,x[q,0]))
    record('eeg_pass1',1,direct(x[tr,:4],y,x[q,:4]))
    record('eeg_anonymous',10,direct(x[tr].mean(1),y,x[q].mean(1)))
    record('eeg_pass_means',10,direct(x[tr].reshape(len(y),10,k,-1).mean(2),y,
                                            x[q].reshape(len(yt),10,k,-1).mean(2)))
    def flashmeta(E):
        slot=np.full_like(E,.25)
        slot[:,:4]=0;slot[:,0]=1
        return slot
    perf=[{**meta,'window':view,'flash_auc':auc(Yq,eq),'tail_auc':auc(Yq[:,k:],eq[:,k:]),
           'first_pass_auc':auc(Yq[:,:k],eq[:,:k])} for view,eq in [('post',zq),('pre',zp),('position',flashmeta(zq))]]
    dest=OUT/g
    dest.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest/('%02d.npz'%person),**predictions,answer=yt,ids=dq,flash=zq,pre=zp,
                        key=raw.key[q],frame=raw.frame[q],folds=folds)
    return metrics,weights,perf


def run(g):
    raw=collect(g,['key','person','phase','cue','digits','frame','flash','instruction'])
    x=flat(bins(raw.flash,'post'))
    pre=flat(bins(raw.flash,'pre'))
    instr=flat(bins(raw.instruction,'post'))
    del raw.flash,raw.instruction
    rows=[[],[],[]]
    for s in sorted(set(raw.person[raw.phase=='Q'])):
        parts=fit_subject(g,s,raw,x,pre,instr,np.random.default_rng(37800+100*LCD.index(g)+int(s)))
        for a,b in zip(rows,parts):a.extend(b)
    for name,values in zip(['accuracy','weights','auc'],rows):
        pd.DataFrame(values).to_csv(OUT/(g+'_'+name+'.csv'),index=False)
    print(g,len(rows[0]),len(rows[1]),len(rows[2]),flush=True)

def idx(g,people,draw=10000,seed=378):
    rng=np.random.default_rng(seed)
    I=[np.flatnonzero(np.asarray(people)==u) for u in sorted(set(people))]
    return np.column_stack([rng.choice(q,(draw,len(q))) for q in I])


def interval(x,i):
    lo,hi=np.quantile(np.asarray(x)[i].mean(axis=1),[.025,.975])
    return dict(estimate=np.mean(x),ci025=lo,ci975=hi)


def readout(codes=LCD):
    def get(tag):
        return pd.concat([pd.read_csv(OUT/(g+'_'+tag+'.csv')) for g in codes],ignore_index=True)
    hits,w,flash=(get(t) for t in ('accuracy','weights','auc'))
    acc=[];deltas=[];pars=[];event=[]
    for group in list(codes)+(['LCD','calibrated','fallback'] if len(codes)==3 else []):
        def pick(df):
            if group in codes:return df[df.g==group]
            if group=='LCD':return df
            return df[df.calibration==('own' if group=='calibrated' else 'pool')]
        z=pick(hits).sort_values(['g','person'])
        who=z.drop_duplicates(['g','person'])
        if len(who)==0:continue
        i=idx(group,who.g)
        base=dict(g=group,persons=len(who),blocks=int(who.n.sum()))
        for (m,model),d in z.groupby(['passes','model']):
            a=d.accuracy.to_numpy()
            assert len(d)==len(who)
            acc.append(dict(**base,passes=m,model=model,micro=d.correct.sum()/d.n.sum(),
                  balanced=d.balanced.mean(),bits=d.loss_bits.mean(),**interval(a,i)))
        p=z.pivot(index=['g','person'],columns=['passes','model'],values='accuracy')
        def delta(m,name,a,b):
            v=(a-b).to_numpy()
            deltas.append(dict(**base,passes=m,contrast=name,win=int((v>1e-10).sum()),
                         tie=int((abs(v)<=1e-10).sum()),lose=int((v<-1e-10).sum()),**interval(v,i)))
        for m in range(1,11):
            for a,b in [('joint','eeg'),('joint','sym_joint'),('joint','cyclic_average'),
                ('joint','wrong_order'),('joint','zero_eeg'),('order','eeg'),('eeg','eeg_raw')]:
                delta(m,a+'_minus_'+b,p[m,a],p[m,b])
        delta(9,'keep_first_minus_drop_first',p[9][['omit_'+str(u) for u in range(2,11)]].mean(axis=1),p[9,'omit_1'])
        delta(9,'drop_last_minus_drop_first',p[9,'omit_10'],p[9,'omit_1'])
        delta(10,'full_minus_drop_first',p[10,'eeg_raw'],p[9,'omit_1'])
        for m,d in pick(w).groupby('passes'):
            pars.append(dict(**base,passes=m,negative_eeg=(d.weight_eeg<0).sum(),
                  negative_blind=(d.eeg_only<0).sum(),**{k:d[k].mean() for k in [
                  'weight_eeg','eeg_only','first_l2','tail_l2','slot_l2']}))
        for a,d in pick(flash).sort_values(['g','person']).groupby('window'):
            for h in ('flash_auc','tail_auc','first_pass_auc'):
                event.append(dict(**base,window=a,subset=h,**interval(d[h].to_numpy(),i)))
    for name,data in zip(('commands','paired','weights','events'),(acc,deltas,pars,event)):
        tab(378,name,data)


if __name__=='__main__':
    for g in sys.argv[1:]:
        if g=='summary':readout()
        elif g in LCD:run(g)
        else:raise ValueError(g)
