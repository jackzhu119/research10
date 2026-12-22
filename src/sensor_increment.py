"""S240. Disjoint run scores for learning, unseen participants for calibration,
unseen sessions for evaluation. Sensor ranking uses a single trial only."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from choice_logit import histories,fit,logp,tie_score
from choice_bets import ranks
from thapa_history import streamed,corrected
from thapa_native import CH,CHANNELS,KEY,WINDOWS,indices,ROOT
from thapa_audit import trials
from thapa_classify import GROUPS,lda,features,lag_indices,G

GRP=dict(E=GROUPS['EEG31'],O=GROUPS['EOG'],A=GROUPS['ACC'],Q=CHANNELS[31:35],C=GROUPS['CENTRAL'])
COMB=['H','E','O','HE','HO','HA','HOA','HEOA','HQA','HQAE','HQAC']
FAMILY=[(j,'HE','H')for j in WINDOWS[:3]]+[
     ('pre','HO','H'),('pre','HOA','H'),('pre','HEOA','HOA'),('pre','HQAE','HQA'),('pre','HQAC','HQA'),('early','HEOA','H')]

def folds(u):
    for pid,v in u.groupby('person'):
        train=v[v.day==1]
        test=v[v.day>1]
        for run,g in train.groupby('run'):
            source=train[train.run!=run]
            if source.y.nunique()!=4:raise ValueError(('incomplete training',pid,run))
            yield source.index.values,g.index.values
        if len(test):yield train.index.values,test.index.values

def make_sensors(t,x,base):
    u=streamed(t)[0].reset_index(names='native')
    parts=list(folds(u))
    np.testing.assert_equal(np.sort(np.concatenate([b for a,b in parts])),np.arange(len(u)))
    y=u.y.to_numpy(int)
    z=np.full((len(u),len(GRP),len(WINDOWS),4),np.nan)
    xx=x[u.native.values]
    for j,m in enumerate(GRP):
        for i in range(len(WINDOWS)):
            b=xx[:,i][:,indices(CH,GRP[m])].reshape(len(xx),-1)
            for tr,te in parts:
                z[te,j,i]=lda(b[tr],y[tr],b[te])
    assert np.isfinite(z).all()
    held=u.day.values>1
    with np.load(base/'s236/primary.npz')as s:
        np.testing.assert_equal(u.native.values[held],s['index'])
        v=s['scores']
        for m,g in zip('EOAC',['EEG31','EOG','ACC','CENTRAL']):
            np.testing.assert_allclose(z[held,list(GRP).index(m)],v[:,G.index(g)],atol=1e-9,rtol=1e-11)
    return u,z

def history(u):
    p=u.previous.to_numpy(int)
    # Row t contains only previous releases of the current valid segment.
    lag=np.ones((len(u),4),int);rank=np.zeros_like(lag);cnt=np.zeros_like(lag)
    for _,g in u.groupby(KEY+['segment'],sort=False):
        a,b,c,_=histories(g.y.to_numpy(int),4)
        lag[g.index]=a;rank[g.index]=b;cnt[g.index]=c
        np.testing.assert_equal(g.depth.values,np.arange(len(g)))
    prev=np.eye(20)[4*(p[:,None]+1)+np.arange(4)]
    start=np.eye(4)[None,:,:]*(u.trial.to_numpy()==1)[:,None,None]
    return np.concatenate((prev,np.log2(lag)[...,None],np.eye(4)[rank],(cnt-cnt.mean(1,keepdims=True))[...,None],
                            (cnt==0)[...,None],start),axis=-1)

def prepare(u,s):
    held=u.day.to_numpy()>1
    train=~held
    m=u.person.to_numpy()
    for pid in np.unique(m[held]):
        tr=np.flatnonzero(train&(m!=pid));te=np.flatnonzero(held&(m==pid))
        assert len(tr)>0 and len(te)>0 and not set(m[tr])&set(m[te])
        yield pid,tr,te

def design(v,method):
    return np.concatenate([v[k]for k in method],axis=-1)
def calibrate(u,s):
    d={'H':history(u)}
    y=u.y.to_numpy(int)
    norms=ranks(s)
    pairs=lag_indices(u)
    previous=np.full(len(u),-1);previous[pairs]=pairs-1
    fits=[];logqs=[]
    for t,window in enumerate(WINDOWS):
        for j,k in enumerate(GRP):d[k]=norms[:,j,t,:,None]
        for m in COMB:
            x=design(d,m)
            for pid,tr,te in prepare(u,s):
                w,gap=fit(x[tr],y[tr])
                fits.append(dict(person=pid,window=window,method=m,n=len(tr),bound=gap,
                        **{name:w[len(w)-len(m)+i]for i,name in enumerate(m) if name!='H'}))
                q=logp(x[te],w)
                who=te[previous[te]>=0]
                lag={k:(d[k][who] if k=='H' else d[k][previous[who]])for k in m}
                p=logp(design(lag,m),w)
                logqs.append((t,COMB.index(m),te,q,who,p))
    scores=np.full((2,len(u),len(WINDOWS),len(COMB),4),np.nan)
    for i,j,te,q,who,p in logqs:
        scores[0,te,i,j]=q;scores[1,who,i,j]=p
    assert np.isnan(scores[:,u.day==1]).all()
    assert np.isfinite(scores[0,u.day>1]).all()
    assert np.isfinite(scores[1,(u.day>1)&(u.previous>=0)]).all()
    assert np.isnan(scores[1,u.previous<0]).all()
    for j in range(1,len(WINDOWS)):
        np.testing.assert_equal(scores[:,:,j,0],scores[:,:,0,0])
    return scores[:,u.day>1],pd.DataFrame(fits)

def performance(v,scores):
    y=v.y.to_numpy(int)
    selections=[('all',0,v.day>1),('adjacent',0,v.previous>=0),('old_score',1,v.previous>=0),
                ('no_overlap',0,v.rt>=.5),('automatic',0,v.manual.eq(0))]
    for name,j,b in selections:
        for pid in v.person.unique():
            ix=(b&(v.person==pid)).values
            if not ix.any():continue
            a=scores[j,ix]
            assert np.isfinite(a).all()
            np.testing.assert_allclose(np.exp(a).sum(-1),1.,atol=1e-12)
            l=np.take_along_axis(a,y[ix,None,None,None],axis=-1)[...,0]+np.log(4)
            acc=tie_score(a,y[ix,None,None])
            prob=np.exp(a)
            brier=1-2*np.exp(l-np.log(4))+(prob**2).sum(-1)
            confidence=prob.max(-1)
            res=[h.mean(0)for h in [l,acc,brier,confidence]]
            for i,window in enumerate(WINDOWS):
                for k,m in enumerate(COMB):
                    yield dict(subset=name,person=pid,n=ix.sum(),window=window,method=m,
                         **{key:z[i,k]for key,z in zip(['nats','accuracy','brier','confidence'],res)})

def contrast(h,name,metric):
    p=h[h.subset==name].pivot(index='person',columns=['window','method'],values=metric)
    return corrected({window+'_'+k+'-'+j:p[window,k]-p[window,j]for window,k,j in FAMILY}).assign(subset=name,metric=metric)
def main(base):
    out=ROOT/'results/S240';out.mkdir(exist_ok=True);pri=base/'s240';pri.mkdir(exist_ok=True)
    t,mu,p=trials(base,True)
    u,z=make_sensors(t,features(mu,p),base)
    np.savez_compressed(pri/'sensors.npz',index=u.native,groups=list(GRP),windows=WINDOWS,z=z)
    scores,fits=calibrate(u,z)
    v=u[u.day>1]
    np.savez_compressed(pri/'predictions.npz',index=v.native,methods=COMB,windows=WINDOWS,logq=scores)
    fits.to_csv(pri/'fit.csv',index=False)
    h=pd.DataFrame(performance(v,scores))
    h.to_csv(pri/'people.csv',index=False)
    g=h.groupby(['subset','window','method']);s=g[['accuracy','nats','brier','confidence']].mean()
    s['people']=g.n.size();s['n']=g.n.sum();s.to_csv(out/'summary.csv')
    x=contrast(h,'all','nats');x.to_csv(out/'tests.csv',index=False)
    a=pd.concat([contrast(h,k,m)for k in h.subset.unique()for m in ['nats','accuracy']if (k,m)!=('all','nats')])
    a.to_csv(out/'sensitivity.csv',index=False)
    f=fits.groupby(['window','method']);b=f[list(GRP)].mean();b['max_loss_gap']=f.bound.max();b['min_train']=f.n.min()
    b.to_csv(out/'calibration.csv')
    print(s.loc['all','pre'].round(4).to_string())
    print(x[['test','n','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
