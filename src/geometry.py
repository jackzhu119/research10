"""S15. Pre-fixed trajectory geometry probe. The goal task never receives Y."""
import json,sys
from pathlib import Path
import pandas as pd
import numpy as np
from stats_common import describe,holm
from softmax import Logistic,metrics

def blocks(q):
    d=q[:,-1]-q[:,0]
    x,y=d.T
    a=np.diff(q,axis=1)
    k=np.column_stack([d,a.reshape(len(a),-1),q[:,-1]-q[:,-5],q[:,4]-q[:,0],x*x,x*y,y*y])
    centered=a-a.mean(axis=1,keepdims=True)
    var=np.mean(centered**2,axis=1)
    v=np.column_stack([k,np.log(np.maximum(var,1e-16))])
    def corr(shift):
        num=(centered[:,:,0]*np.roll(centered[:,:,1],shift,axis=1)).mean(1)
        sd=np.sqrt(var.prod(1))
        return np.divide(num,sd,out=np.zeros_like(sd),where=sd>0)
    return {'D':d,'K':k,'V':v,'C':np.column_stack([v,corr(0)]),'sham':np.column_stack([v,corr(a.shape[1]//2)])}

def trial_scores(m,q,ms):
    msk=m[:,1]>7
    assert len(set(m[~msk,0]))==21 and len(set(m[msk,0]))==41
    assert not set(m[msk,0]).intersection(m[~msk,0])
    qs=q[:,:ms//40+1,:]
    ready=(m[:,6]>ms)&np.isfinite(qs).all(axis=(1,2))
    events=pd.DataFrame(dict(person=m[:,0],session=m[:,1],late=msk,
                        scheduled=1,ready=ready,stopped=m[:,6]<=ms,missing=(~ready)&(m[:,6]>ms)))
    coverage=events.groupby(['late','session']).agg({'person':'nunique','scheduled':'sum','ready':'sum','stopped':'sum','missing':'sum'}).reset_index()
    coverage['ms']=ms
    y=m[ready,4]
    u=m[ready,5]
    test=msk[ready]
    w=np.where((u!=0)&((u<=2)!=(y<=2)),np.where(u%2,1,-1),0)
    data=blocks(qs[ready])
    audit=[];scores=[]
    for task,target in [('goal',y-1),('wrong',w+1)]:
        groups=np.zeros(len(y),int) if task=='goal' else y
        for name,features in data.items():
            k=4 if task=='goal' else 3
            logp=np.full((test.sum(),k),np.nan)
            for g in np.unique(groups):
                tr=(groups==g)&~test;te=(groups==g)&test
                mod=Logistic().fit(features[tr],target[tr])
                assert np.array_equal(mod.classes,np.arange(k))
                logp[groups[test]==g]=mod.logprob(features[te])
                audit.append(dict(ms=ms,task=task,model=name,condition=g,train=tr.sum(),test=te.sum(),dim=features.shape[1],gradient=mod.maxgrad))
            d=pd.DataFrame(dict(ms=ms,task=task,model=name,person=m[ready,0][test],**metrics(logp,target[test])))
            scores.append(d.groupby(['ms','task','model','person']).mean().reset_index())
    return pd.concat(scores),pd.DataFrame(audit),coverage,events[msk].groupby('person').ready.mean()

def analyze(cache,out):
    with np.load(cache/'prefix.npz') as a:m,q=a['keys'],a['points']
    rows=[]; audit=[]; counts=[]; absolute=[]
    for ms in [1000,480]:
        df,fit,coverage,support=trial_scores(m,q,ms)
        audit.append(fit);counts.append(coverage)
        for task,d in df.groupby('task'):
            for metric in ['loss','accuracy','brier']:
                mat=d.pivot(index='person',columns='model',values=metric)
                assert len(mat)==41 and support.index.equals(mat.index)
                for k in mat:
                    x=mat[k].values
                    absolute.append(dict(ms=ms,task=task,model=k,metric=metric,n=len(x),mean=x.mean(),sd=x.std(ddof=1)))
                for a,b in [('D','K'),('D','C'),('K','V'),('K','C'),('V','C'),('sham','C')]:
                    gain=(mat[b]-mat[a])*(1 if metric=='accuracy' else -1)
                    main=(ms==1000 and metric=='loss' and a in ['K','V'] and b=='C')
                    rows.append(dict(ms=ms,task=task,metric=metric,baseline=a,added=b,primary=main,
                                     all_scheduled_gain=(gain*support).mean(),**describe(gain)))
    est=pd.DataFrame(rows)
    assert est.primary.sum()==4
    est.loc[est.primary,'holm']=holm(est.loc[est.primary,'p'])
    out.mkdir(exist_ok=True,parents=True)
    est.to_csv(out/'improvements.csv',index=False)
    pd.DataFrame(absolute).to_csv(out/'performance.csv',index=False)
    pd.concat(audit).to_csv(out/'fits.csv',index=False)
    pd.concat(counts).to_csv(out/'support.csv',index=False)
    print(est.loc[est.primary,['task','baseline','estimate','lo','hi','positive','holm']].round(7).to_string(index=False))

if __name__=='__main__': analyze(Path(sys.argv[1]),Path(sys.argv[2]))
