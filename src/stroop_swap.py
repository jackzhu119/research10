"""S342. Factorial exchange test on fixed quota sequences."""
import numpy as np
import pandas as pd
from slice_effect import score,single
from balanced_trials import read
from stats_common import describe,holm
from measure_source import ROOT,BASE

def train(data,y):
    x=data['x']
    # Same-block times 2..7, full-sample training study only.
    f=x[...,0:6].ravel();s=x[...,1:7].ravel()
    return np.linalg.lstsq(np.c_[np.ones(len(f)),f,s],y[...,1:7].ravel(),rcond=None)[0]
def profile(x,y,fit,mu,lag):
    # arrays are indexed by people, arm, group, position
    effects=[];length=x.shape[-1]
    for t in range(lag,7):
        s=t-lag
        a=x[...,s];b=x[...,t];v=y[...,t]
        w=score(x,[s,t],t+1)
        single_w=single(x,[s,t],t+1)
        fitted=fit[0]+fit[1]*a+fit[2]*b
        signal=v-fitted
        # Conventional comparison holds no other positions fixed.
        # Use the four known marginal cell probabilities, not a fitted
        # denominator that could be zero for a participant.
        seq=(a+b).astype(int)
        marginal=np.choose(seq,[6*5/72,6*3/72,3*2/72])
        conventional=(1-2*(seq==1))/marginal
        r={'adjusted':w*signal,'raw':w*v,'pair':single_w*signal,
           'ordinary':conventional*signal,'mass':abs(w)/4,
           'supported':(w!=0).astype(float)}
        if s>=1:r['prior']=w*(y[...,s-1]-mu)
        effects.append((t,r))
    return effects

def stats(d):
    rows=[]
    for study,v in d[d.study>1].groupby('study'):
        z=v.pivot(index='person',columns=['outcome','span','method'],values='effect')
        s=z['correct','all1','adjusted']
        comps=dict(current=s,prior=z['correct','common1','prior'],
           lag_specific=z['correct','common1','adjusted']-z['correct','common2','adjusted'],
           available=z['available','all1','adjusted'])
        for label,x in comps.items():rows.append(dict(study=study,comparison=label,**describe(x)))
    h=pd.DataFrame(rows);assert len(h)==12
    for k in ['p','sign_p']:h['holm_'+k]=holm(h[k])
    return h

def run():
    dst=BASE/'s342out';dst.mkdir(exist_ok=True)
    out=ROOT/'results/S342';out.mkdir(exist_ok=True)
    a=[];position=[];cells=[]
    src=read(1)
    for study in range(1,5):
        d=read(study);x=d['x']
        for label in ['correct','available','error','time','x']:
            y=d[label];model=train(src,src[label]);mu=src[label].mean()
            for lag in [1,2]:
                z=profile(x,y,model,mu,lag)
                for t,v in z:
                    for mk,b in v.items():
                        h=b.mean(axis=(1,2))
                        position.append(dict(study=study,outcome=label,lag=lag,t=t+1,
                                     method=mk,mean=h.mean(),sd=h.std(ddof=1)))
                for span in (['all1','common1']if lag==1 else ['common2']):
                    selected=[v for t,v in z if span=='all1'or t>=2]
                    for method in sorted(set.intersection(*map(set,selected))):
                        u=np.stack([q[method]for q in selected],axis=-1)
                        g=u.mean(axis=(1,2,3))
                        for j,f in enumerate(g):
                            a.append(dict(study=study,outcome=label,person=j,span=span,
                                         method=method,effect=f,second=np.mean(u[j]**2)))
            c=x[...,0:6];b=x[...,1:7];val=y[...,1:7]
            means=[]
            for j in range(2):
                for h in range(2):
                    mask=(c==j)&(b==h)
                    assert (mask.sum((1,2,3))>0).all()
                    means.append((mask*val).sum((1,2,3))/mask.sum((1,2,3)))
            diff=means[3]-means[1]-means[2]+means[0]
            cells.append(dict(study=study,outcome=label,contrast=diff.mean(),sd=diff.std(ddof=1),
                              **{key:v.mean()for key,v in zip(['c00','c01','c10','c11'],means)}))
    v=pd.DataFrame(a)
    v.to_csv(dst/'effects.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(position).to_csv(out/'position.csv',index=False)
    pd.DataFrame(cells).to_csv(out/'marginal.csv',index=False)
    u=v[~v.method.isin(['mass','supported'])].pivot(index=['study','span','method','person'],columns='outcome',values='effect')
    np.testing.assert_allclose(u.correct,u.available-u.error,atol=2.e-11)
    g=v.groupby(['study','span','method','outcome']).agg(n=('person','size'),mean=('effect','mean'),
      sd=('effect','std'),median=('effect','median'),second=('second','mean'))
    g.to_csv(out/'effects.csv')
    h=stats(v);h.to_csv(out/'tests.csv',index=False)
    print(h[['study','comparison','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))
    print(g.xs(('all1','correct'),level=('span','outcome')).round(5).to_string())
if __name__=='__main__':run()
