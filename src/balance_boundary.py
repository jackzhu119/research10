"""S340. Directional composition, response availability and exact lag geometry.

The same-block average over ALL future positions of a given response is a
deterministic function of the observed prefix. That pooled identity cannot
validate a propensity model. The next-versus-final contrast can falsify it.
A nonzero difference across blocks may reflect an order algorithm, state
carryover, outcome censoring or chance, not necessarily a neural mechanism.
"""
import numpy as np
import pandas as pd
from balanced_trials import read,probabilities,previous
from stats_common import describe,holm
from measure_source import ROOT,BASE

def particle(y):
    return y.reshape(len(y),-1).mean(1)

def endpoints(x,y,center):
    q,p,rho=probabilities(x)
    n=x.shape[-1];N=n*x.shape[-2];var=q*(1-q)
    def flat(a):return a.reshape(*a.shape[:-2],-1)
    s=flat(x)-q;u=flat(y)-center
    # Remaining fraction just AFTER source position.
    nxt=np.roll(p,-1,axis=-1);nxt[...,-1]=q
    future=flat(nxt)-q
    at=np.arange(N)
    pooled={k:[]for k in ['within','outside','long']}
    law={k:[]for k in pooled}
    summaries=[]
    for lag in range(1,19):
        same=(at[:-lag]//n==at[lag:]//n)
        A=s[...,lag:]*u[...,:-lag]/var
        H=future[...,:-lag]*same*u[...,:-lag]/var
        for tag,key in [('within',same),('cross',~same),('all',np.ones_like(same))]:
            if not np.any(key):continue
            a=particle(A[...,key]);h=particle(H[...,key])
            summaries.append(dict(lag=lag,kind=tag,per_condition=key.sum(),
                value=a.mean(),prefix=h.mean(),residual=(a-h).mean(),sd=a.std(ddof=1),
                prefix_sd=h.std(ddof=1),residual_sd=(a-h).std(ddof=1),
                positive=(a>0).sum(),people=len(a)))
        for tag,key in ([('within',same),('outside',~same)] if lag<=8 else [('long',~same)]):
            pooled[tag].append(A[...,key]);law[tag].append(H[...,key])
    def combine(l):return {k:particle(np.concatenate(v,axis=-1))for k,v in l.items()}
    v=combine(pooled);g=combine(law)
    np.testing.assert_allclose(v['within'],g['within'],atol=1.e-12)
    v['next_last']=particle((x[...,1:-1]-x[...,-1:])*(y[...,:-2]-center)/var)
    v['boundary']=v['within']-v['outside']
    return summaries,v

def audit(x,available,error,mu,study):
    q,p,_=probabilities(x)
    a=x[...,:-1]
    v=available[...,:-1]
    u=x[...,1:]-p[...,1:]
    rows=[]
    for ix,tag in enumerate(['control','deplete']):
        for code in [0,1]:
            for seen in [0,1]:
                mask=(a[:,ix]==code)&(v[:,ix]==seen)
                g=(mask*u[:,ix]).sum((1,2));size=mask.sum((1,2))
                val=g.sum()/size.sum()
                se=(g-val*size).std(ddof=1)/np.sqrt(len(g))/size.mean()
                rows.append(dict(study=study,condition=tag,previous_incongruent=code,
                 previous_seen=seen,pairs=size.sum(),contributing=(size>0).sum(),gap=val,se=se))
    diagnostics=[]
    for label,y in [('available',available),('error',error),('correct',available-error)]:
        pre=previous(y-mu[label])
        w=(x-p)*pre/(q*(1-q))
        for ix,tag in enumerate(['control','deplete']):
            for j in range(8):
                z=w[:,ix,:,j+1].mean(-1)
                diagnostics.append(dict(study=study,condition=tag,source=j+1,label=label,
                  score=z.mean(),sd=z.std(ddof=1),n=len(z)))
    return rows,diagnostics
def run():
    d=BASE/'s340out';d.mkdir(exist_ok=True)
    out=ROOT/'results/S340';out.mkdir(exist_ok=True)
    t=read(1);mu={k:v.mean()for k,v in t.items()}
    mu['x']=1/3
    g=[];curves=[];rows=[];diag=[]
    for i in range(1,5):
        v=read(i);x=v['x']
        for k,y in v.items():
            moments,est=endpoints(x,y,mu[k])
            for z in moments:curves.append(dict(study=i,outcome=k,**z))
            for name,q in est.items():
                g.extend(dict(study=i,outcome=k,contrast=name,person=j,value=z)for j,z in enumerate(q))
        a,b=audit(x,v['available'],v['error'],mu,i)
        rows.extend(a);diag.extend(b)
    a=pd.DataFrame(g);c=pd.DataFrame(curves)
    tmp=c.pivot(index=['study','lag','kind'],columns='outcome',values='value')
    np.testing.assert_allclose(tmp.correct,tmp.available-tmp.error,atol=1.e-12)
    a.to_csv(d/'contrasts.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    c.to_csv(out/'lag.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'missing.csv',index=False)
    pd.DataFrame(diag).to_csv(out/'innovation.csv',index=False)
    h=a.groupby(['study','outcome','contrast']).value.agg(['size','mean','median','std'])
    h.to_csv(out/'boundary.csv')
    f=a[(a.outcome=='correct')&a.contrast.isin(['boundary','next_last','long'])&(a.study>1)]
    effects=[dict(study=i,contrast=k,**describe(v.value))for (i,k),v in f.groupby(['study','contrast'])]
    t=pd.DataFrame(effects);assert len(t)==9
    t['holm_p']=holm(t.p);t.to_csv(out/'tests.csv',index=False)
    print(t[['study','contrast','estimate','lo','hi','positive','negative','holm_p']].round(7).to_string(index=False))
    print(h['mean'].unstack().round(5).to_string())
    print(pd.DataFrame(rows).query('study==3').round(5).to_string(index=False))
if __name__=='__main__':run()
