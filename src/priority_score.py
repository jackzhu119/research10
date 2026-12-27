"""S518. Score both generative mechanisms and prefix-only votes after freezing."""
import numpy as np
import pandas as pd
from priority_assignment import select,displays,describe,first_pair,OUT,NAMES,DRAWS
from typing_packets import digest
from first_order import ROOT,tab
from fit_forecasts import load
from appliance_eeg import idx,interval
from fit_clinical_score import win


def assess(f):
    g=displays(f)
    x=load('display',f)['code'].reshape(55,14)
    y=load('answers',f)['target'].reshape(55,14)
    bits=y.any(1)
    selected=np.where(bits,np.where(y,x,-1).max(1),-1)
    measured=describe(g,selected)[0]
    with np.load(OUT/'sim'/f'{f:03d}.npz')as z:
        u=z['prediction']
        sampled=np.stack([z[k]for k in ('uniform','priority')])
    q=g[bits]==selected[bits,None]
    assert np.all(q.sum(1)==1)
    rank=u[bits]
    r=rank[q][:,None]
    score=(((r>rank)+.5*(r==rank)).sum(1)-.5)/13
    hit=np.mean([win(row,b)for row,b in zip(rank,q)])
    novel=np.array([~np.isin(a,b)for a,b in zip(g,np.vstack((np.full((1,14),-1),g[:-1])))])[bits]
    neg_hit=np.mean([win(row,b)for row,b in zip(novel,q)])
    stats=dict(**dict(zip(NAMES,measured)),history=1-measured[0],novel_hit=neg_hit,
               forecast=score.mean(),hit=hit,forecast_early=score[:28].mean(),forecast_late=score[28:].mean())
    pair=None
    if bits[:2].all():
        k=len(set(g[0])&set(g[1]))
        p,a=first_pair(14,14,k)
        carry=int(selected[1]in g[0])
        pair=dict(k=k,p=p,expected=a,reused=carry,actual=.5+.5*(14*carry-k)/13)
    return measured,sampled,stats,pair


def summary():
    check=pd.read_csv(ROOT/'results/S518/seal.csv').iloc[0].to_dict()
    assert digest(list((OUT/'sim').glob('*.npz')))==check
    v=select()
    records=[];pairs=[];null=[];actual=[]
    for f,h in v[v.default].iterrows():
        z,q,m,b=assess(f)
        head=dict(file=f,person=h.people,mode=h.task)
        actual.append(z);null.append(q)
        records.append(dict(**head,**m))
        if b is not None:pairs.append(dict(**head,**b))
    d=pd.DataFrame(records);a=pd.DataFrame(pairs)
    d.to_csv(OUT/'metrics.csv',index=False);a.to_csv(OUT/'first_pair.csv',index=False)
    observed=np.stack(actual)
    arrays=np.stack(null)
    assert arrays.shape==(72,2,DRAWS,6)
    g=d.groupby('person').mean(numeric_only=True)
    I=idx('pooled',[0]*len(g),seed=518)
    summaries=[dict(metric=k,people=len(g),files=len(d),**interval(g[k].to_numpy(),I))
                       for k in list(d.columns)[3:]]
    tab(518,'scores',summaries)
    steps=[]
    for tag,s in [('both',d),*d.groupby('mode')]:
        ix=[w.index.to_numpy()for _,w in s.groupby('person')]
        obs=np.mean([observed[j].mean(0)for j in ix],0)
        reference=np.mean([arrays[j].mean(0)for j in ix],0)
        for i,method in enumerate(['uniform','priority']):
            for k,v0 in enumerate(NAMES):
                m=reference[i,:,k]
                lo,hi=np.quantile(m,[.025,.975])
                steps.append(dict(mode=tag,method=method,files=len(s),people=len(ix),draws=len(m),measure=v0,
                              observed=obs[k],average=m.mean(),lo=lo,hi=hi,delta=obs[k]-m.mean()))
    tab(518,'generative',steps)
    tab(518,'initial',[dict(files=len(a),people=a.person.nunique(),
       prediction=a.expected.mean(),observed=a.actual.mean(),mean_carry=a.reused.mean(),expected_carry=a.p.mean(),
       min_shared=a.k.min(),max_shared=a.k.max())])
    tab(518,'coverage',v.groupby(['task','default']).agg(files=('people','size'),people=('people','nunique'),
                 inquiries=('count','sum'),with_target=('present','sum')).reset_index())
    b=pd.DataFrame(steps)
    print(b[b['mode']=='both'][['method','measure','observed','average','lo','hi','delta']].round(5).to_string(index=False))
    t=pd.DataFrame(summaries)
    print(t.iloc[6:][['metric','estimate','ci025','ci975']].round(5).to_string(index=False))
    print('initial',len(a),a.expected.mean(),a.actual.mean())


if __name__=='__main__':summary()
