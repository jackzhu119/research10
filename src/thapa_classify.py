"""S236. Native-window, session-disjoint within-person classification."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.covariance import LedoitWolf
from thapa_native import indices,CH,CHANNELS,CENTRAL,WINDOWS,ROOT,KEY
from thapa_audit import trials
from thapa_history import streamed,credits,SIGNS,corrected
GROUPS={'EEG31':CHANNELS[:31],'EOG':['HEOG','VEOG'],'CENTRAL':CENTRAL,
        'ACC':['X','Y','Z'],'FRONT':['FRONT'],'OCC':['OCC']}
G=list(GROUPS)
def features(mu,power,relative=False):
    reference=mu[:,0:1] if relative else mu
    return np.concatenate((mu-reference.mean(-1,keepdims=True),power[...,None]),-1)
def lda(a,y,b,c=4):
    """Equal priors. Never use held rows in the centering, scale or covariance."""
    if set(y)!=set(range(c)) or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):raise ValueError
    m=a.mean(0);v=a.std(0);v=np.where(v>0,v,1.)
    x=(a-m)/v;z=(b-m)/v
    d=np.stack([x[y==j].mean(0) for j in range(c)])
    if not d.any():return np.zeros((len(b),c))
    err=x-d[y]
    model=LedoitWolf(assume_centered=True).fit(err)
    w=model.precision_@d.T
    return z@w-.5*(w*d.T).sum(axis=0)
def classify(t,x):
    u,_=streamed(t)
    ix=[];score=[];skipped=[]
    for pid,g in u.groupby('person',sort=True):
        a=g[g.day==1];b=g[g.day>1]
        if not len(b):continue
        if a.y.nunique()!=4:
            skipped.append(dict(person=pid,train=len(a),held=len(b)))
            continue
        v=np.zeros((len(b),len(G),len(WINDOWS),4))
        for i,name in enumerate(G):
            ch=indices(CH,GROUPS[name])
            for j in range(len(WINDOWS)):
                data=x[:,j][:,ch].reshape((len(x),-1))
                v[:,i,j]=lda(data[a.index],a.y.to_numpy(int),data[b.index])
        ix.extend(b.index);score.append(v)
    z=np.concatenate(score)
    assert np.isfinite(z).all()
    return u.loc[ix],z,skipped

def lag_indices(u):
    by=u.groupby(KEY+['segment'],sort=False)
    prev=by['trial'].shift()
    if not (u.trial[prev.notna()]==1+prev.dropna()).all():raise ValueError('gap')
    k=np.flatnonzero(prev.notna().to_numpy())
    np.testing.assert_equal(u.previous.values[k],u.y.values[k-1])
    return k

def assess(u,z,mode):
    y=u.y.to_numpy(int)
    pairs=lag_indices(u)
    selections=[('current',np.arange(len(y)),np.arange(len(y))),('adjacent',pairs,pairs),
        ('lag_signal',pairs-1,pairs),('lag_target',pairs,pairs-1)]
    if mode=='primary':
        j=np.flatnonzero(u.manual.eq(0));selections.append(('auto_held',j,j))
        j=np.flatnonzero(u.manual.eq(1));selections.append(('manual_held',j,j))
        j=np.flatnonzero(u.rt>=.5);selections.append(('nonoverlap_held',j,j))
    for name,a,b in selections:
        v=z[a];l=log_softmax(v,axis=-1)
        sign=np.exp(l)@SIGNS;truth=SIGNS[y[b]]
        d=.5+.5*np.sign(np.where(np.abs(sign)<1e-12,0,sign))*truth[:,None,None,:]
        k=y[b,None,None]
        acc=credits(v,k)
        evid=np.take_along_axis(l,k[...,None],axis=-1)[...,0]+np.log(4.)
        for pid in sorted(u.person.unique()):
            keep=u.person.to_numpy()[b]==pid
            if not keep.any():continue
            w=np.bincount(y[b][keep],minlength=4)
            ac=acc[keep].mean(0);ba=np.full_like(ac,np.nan)
            if np.min(w)>0:
                ba=np.average(acc[keep],weights=1/w[y[b][keep]],axis=0)
            nats=evid[keep].mean(0);binac=d[keep].mean(0)
            for i,m in enumerate(G):
                for j,h in enumerate(WINDOWS):
                    yield dict(mode=mode,which=name,person=pid,modality=m,window=h,
                        n=keep.sum(),accuracy=ac[i,j],balanced=ba[i,j],nats=nats[i,j],
                        side=binac[i,j,0],height=binac[i,j,1],water=binac[i,j,2])
def steps(t):
    yield 'primary',t
    yield 'relative',t
    yield 'nonoverlap',t.assign(valid=t.valid&(t.rt>=.5))
    yield 'automatic',t.assign(valid=t.valid&t.manual.eq(0))
    yield 'mat',t.assign(valid=t.valid_mat)

def main(base):
    out=ROOT/'results/S236';out.mkdir(exist_ok=True)
    pri=base/'s236';pri.mkdir(exist_ok=True)
    x,means,powr=trials(base,True)
    records=[];cohort=[]
    for tag,t in steps(x):
        v=features(means,powr,tag=='relative')
        u,z,skipped=classify(t,v)
        np.savez_compressed(pri/(tag+'.npz'),index=u.index,modalities=G,times=WINDOWS,
                   scores=z,y=u.y,person=u.person,previous=u.previous,day=u.day,segment=u.segment)
        cohort.append(dict(mode=tag,people=u.person.nunique(),n=len(u),sessions=u.groupby(KEY[:2]).ngroups,
                     incomplete_training=len(skipped),held_omitted=sum(a['held'] for a in skipped),
                     manual=u.manual.sum(),early_overlap=(u.rt<.5).sum(),adjacent=len(lag_indices(u))))
        records+=list(assess(u,z,tag))
    a=pd.DataFrame(records);a.to_csv(pri/'people.csv',index=False)
    pd.DataFrame(cohort).to_csv(out/'availability.csv',index=False)
    b=a[(a['mode']=='primary')&(a.which=='current')]
    s=b.pivot(index='person',columns=['modality','window'],values='accuracy')
    pre=s['EEG31','pre'];eye=s['EOG','pre']
    effects=corrected(dict(pre_25=pre-.25,pre_before=pre-s['EEG31','before'],eye_25=eye-.25,
           pre_eye=pre-eye,early_25=s['EEG31','early']-.25,accel_25=s['ACC','pre']-.25))
    effects.to_csv(out/'tests.csv',index=False)
    r=a.groupby(['mode','which','modality','window'])
    z=r[['accuracy','balanced','nats','side','height','water']].mean()
    z['n']=r.n.sum();z['people']=r.n.size();z['people_balanced']=r.balanced.count()
    z.to_csv(out/'summary.csv')
    print(pd.DataFrame(cohort).to_string(index=False))
    print(z.loc['primary','current'].accuracy.unstack()[WINDOWS].round(4).to_string())
    print(effects[['test','estimate','lo','hi','positive','holm_p','holm_sign_p']].to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
