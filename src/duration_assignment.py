"""S443. Move a duration assignment independently of waveform evidence.

Label-conditioned diagnostic at evaluation only. It is not a data correction
for prediction, nor a substitute for acquiring responses under randomization.
"""
from itertools import product
import sys
import numpy as np
import pandas as pd
from first_order import BASE,tab
from marker_probes import Frozen,batch_cosine
from marker_inference import read,metrics,features,event_fit,adjust
from marker_views import windows
from marker_substitution import load as load_replays
from donor_carrier import origins,load_donor,choose,CONDITIONS
from rotation_decomposition import save
from appliance_eeg import idx,interval
from composition_scores import sign_test

OUT=BASE/'s443out'
PAIR=np.array(list(product(range(6),range(6,12))))
POSITIVES=np.eye(12,dtype=bool)[PAIR].any(1)
FS=128
DOSE=.05


def shifted(t,y):
    """The extra last column is the common endpoint after the terminal flash.
    Its absolute time is not recorded. Only its shift is known.
    """
    assert t.ndim==1 and len(t)==len(y)==12
    assert y[:6].sum()==y[6:].sum()==1
    U=np.vstack([POSITIVES,np.full((1,12),1/6.)])
    H=np.c_[np.zeros(len(U)),(U-y[None,:]).cumsum(1)]
    assert np.max(abs(H[:,-1]))<1e-12
    s=t+DOSE*H[:,:-1]
    actual=np.flatnonzero((POSITIVES==y).all(1)).item()
    np.testing.assert_array_equal(s[actual],t)
    assert np.diff(s,axis=1).min()>0
    return s,actual


def integer_times(s,t,step=1,phase=0.0):
    # Apply quantization only to displacements from native ticks. A 2-sample
    # frame preserves each marker's pre-existing parity and the factual arm.
    offsets=(s-t)*FS
    q=np.floor(offsets/step+phase+.5).astype(int)*step
    out=np.rint(t*FS).astype(int)+q
    assert np.diff(out,axis=1).min()>0
    return out


def replay(x,g,fs=FS):
    t,j=np.unique(g.ravel(),return_inverse=True)
    assert t[0]>=round(fs*.6) and t[-1]+round(fs*.6)<=len(x)
    _,a,_=windows(x,t,fs,4)
    u=a[j].reshape(len(g),12,12,-1)
    return batch_cosine(u).astype(np.float32).astype(float)


def cross_y(score,truth,A=POSITIVES):
    n,h,k=score.shape
    assert h==len(A)+1
    cur=np.broadcast_to(truth[:,None,:],score.shape)
    new=np.broadcast_to(A[None,:,:],(n,len(A),k))
    def evaluate(v,y):
        t=metrics(v.reshape(-1,k),y.reshape(-1,k))
        return {name:d.reshape(n,-1) for name,d in t.items()}
    obs=evaluate(score,cur)
    moved=evaluate(score[:,:-1],new)
    constant=evaluate(np.broadcast_to(score[:,[-1]],new.shape),new)
    for name,u in constant.items():
        np.testing.assert_allclose(u.mean(1),.5 if name=='auc'else 1/6,atol=1.e-12)
    return obs,moved


def assignment_summary(logits,truth,k0):
    obs,moved=cross_y(logits,truth)
    out={}
    for name,z in obs.items():
        new=moved[name]
        q=z[np.arange(len(z)),k0]
        np.testing.assert_allclose(new[np.arange(len(z)),k0],q,atol=1e-12)
        base=z[:,:-1].mean(1)
        center=z[:,-1]
        chance=.5 if name=='auc'else 1/6
        out[name]=dict(observed=q,randomized=base,equal=center,moved=new.mean(1),
                  aligned_minus_random=q-base,aligned_minus_equal=q-center,
                  moved_minus_chance=new.mean(1)-chance)
    return out


def timing_readouts(P,z,ix,T):
    Y=P.y
    training=features('bi2012',z,ix)
    g=np.diff(T,axis=2).reshape(-1,11)
    values=features('bi2012',{'gaps':g,'links':np.empty((len(g),0))},np.arange(len(g)))
    n,h,k=T.shape
    for key in ('interval','order'):
        S=np.empty((n,h,k));J=S.copy()
        a=values[key].reshape(n,h,k,-1)
        for j in range(5):
            tr=P.f!=j
            F=training[key][tr]
            w=event_fit(F,Y[tr])
            u=event_fit(np.concatenate([P.s[j,tr,:,None],F],axis=2),Y[tr])
            S[~tr]=a[~tr]@w
            J[~tr]=P.erp[~tr,None,:]*u[0]+a[~tr]@u[1:]
        if key=='interval':yield 'interval',S
        if key=='order':
            yield 'order',S
            yield 'joint_order',J
    yield 'erp',np.broadcast_to(P.erp[:,None,:],(n,h,k))


def run(carrier='white'):
    folder=OUT/carrier
    folder.mkdir(exist_ok=True,parents=True)
    g='bi2012'
    _,m,z=read(g)
    ix=np.flatnonzero((m.phase=='online')&(m.person!=1))
    P=Frozen(g,'online',m,z,ix)
    y=P.y
    who=P.who
    d=load_replays(g,m)['cross'][ix,1] if carrier=='white'else None
    cfg=CONDITIONS[0]
    if carrier=='fixation':
        keep=choose(g,who,cfg)
        donor={i:load_donor(u,cfg,FS)for i,u in keep.items()}
        T0=np.zeros(len(ix),int)
        for i in keep:
            take=who==i
            rng=np.random.default_rng([441,12,i,*map(ord,'online')])
            T0[take]=origins(z['gaps'][ix[take]],FS,len(donor[i]),rng)[:,0,0]
    elif carrier!='white':raise KeyError(carrier)
    k0=[];ticks=[];check=[];raw=[]
    t=np.column_stack([np.zeros(len(y)),z['gaps'][ix].cumsum(1)])
    for v,r in zip(t,y):
        s,j=shifted(v,r)
        k0.append(j);ticks.append(s)
    k0=np.array(k0);ticks=np.stack(ticks)
    info=dict(carrier=carrier,people=len(np.unique(who)),groups=len(ix))
    variants=[('sample',1,0.),('frame',2,0.),('frame_early',2,-.375),('frame_late',2,.375)]
    if carrier=='fixation':variants=variants[:1]
    def record(mode,model,var):
        result=assignment_summary(var,y,k0)
        for key,D in result.items():
            raw.append(pd.DataFrame(dict(person=who,ix=ix,metric=key,grid=mode,model=model,**D)))
    if carrier=='white':
        for key,V in timing_readouts(P,z,ix,ticks):
            record('seconds',key,V)
            save(folder/(key+'.npz'),ix=ix,k0=k0,logits=V)
    for mode,step,phase in variants:
        S=np.zeros(ticks.shape);J=np.zeros_like(S);errs=[];shifts=[]
        for i in range(len(ix)):
            u=integer_times(ticks[i],t[i],step,phase)
            np.testing.assert_array_equal(u[k0[i]],np.rint(FS*t[i]).astype(int))
            shifts.append((u[:36]-u[k0[i]]).ravel())
            if carrier=='white':
                rng=np.random.default_rng([434,12,ix[i]])
                u+=FS
                X=rng.normal(size=(int(u[k0[i]].max()+FS+1),8))
            else:
                u+=T0[i]
                X=donor[who[i]]
            C=replay(X,u)
            if carrier=='white':
                err=np.max(abs(C[k0[i]]-d[i]))
                assert err<1.e-6,err
                errs.append(err)
            f=P.f[i]
            a=P.w[0][f]
            b=P.w[1][f]
            S[i]=C@a
            J[i]=P.erp[i][None,:]*b[0]+C@b[1:]
            if i%500==0:print(carrier,mode,i,flush=True)
        if carrier=='fixation':
            with np.load(BASE/'s441out/bi2012-online/fixing_before.npz')as q:
                np.testing.assert_array_equal(q['ix'],ix)
                for name,u in [('cosine',S),('joint_cosine',J)]:
                    delta=abs(q['clock_'+name]-u[np.arange(len(ix)),k0])
                    assert delta.max()<1.e-5
                    errs.append(delta.max())
        check.append(dict(**info,grid=mode,arms=36,factual_parity=max(errs),
                     min_shift=np.min(shifts),max_shift=np.max(shifts),terminal_shift=0))
        record(mode,'cosine',S);record(mode,'joint_cosine',J)
        save(folder/(mode+'.npz'),ix=ix,k0=k0,cosine=S,joint_cosine=J)
    tab(443,carrier+'_audit',check)
    v=pd.concat(raw,ignore_index=True)
    v.to_csv(folder/'scores.csv.gz',index=False)
    scores=[];effects=[]
    for (grid,key,metric),h in v.groupby(['grid','model','metric']):
        a=h.groupby('person').mean(numeric_only=True).drop(columns='ix')
        ii=idx(carrier,[carrier]*len(a),seed=443)
        for q,w in a.items():
            u=w.to_numpy()
            meta=dict(**info,grid=grid,metric=metric,model=key,field=q,**interval(u,ii))
            if '_minus_'in q:
                pos,neg,p=sign_test(u)
                effects.append(dict(**meta,pos=pos,neg=neg,p=p))
            else:scores.append(meta)
    for a,u in zip(effects,adjust([x['p']for x in effects])):a['holm']=u
    tab(443,carrier+'_scores',scores);tab(443,carrier+'_effects',effects)
    print(pd.DataFrame(scores).query("metric=='auc'").pivot(index=['grid','model'],columns='field',values='estimate').round(5).to_string())
    print(pd.DataFrame(effects).query("metric=='auc'and grid in ['sample','seconds']and field=='aligned_minus_random'").round(5).to_string(index=False))


if __name__=='__main__':
    for arg in sys.argv[1:]:run(arg)
