"""S768. Mean cohort curves under a finite randomized audit.

Targets are finite, equally person-weighted benchmark means. Separate the
variance of randomly continuing commands from cohort resampling sensitivity.
"""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np,pandas as pd
from continuation_stop import BASE,ROOT,ALL,KEY,OUT,MODELS,tab,seal,path,files
from continuation import exposure,freeze,audit_moments
from typing_packets import digest

SAVE=BASE/'s768audit'
SIM=8192
BOOT=20000


def frame(job):
    g,i,v=job
    with np.load(path(job,OUT))as z:
        assert z['labels'].tolist()==MODELS
        p=z['choice'];end=z['lengths']
    with np.load(path(job,KEY))as z:
        y=z['answer']
    a=p[:,np.arange(len(y)),:,y].transpose(1,0,2)
    return i,end,a


def boot(bias,plain,adjust,seed):
    npers=len(bias)
    rng=np.random.default_rng(seed)
    d=[]
    for _ in range(BOOT//500):
        w=rng.multinomial(npers,np.ones(npers)/npers,500)/npers
        square=np.mean((w@bias)**2,1)
        p=(w@plain.mean(1))/npers
        a=(w@adjust.mean(1))/npers
        d.append(np.column_stack([p-a,square-a]))
    return np.quantile(np.vstack(d),[.025,.975],axis=0)


def one(g):
    data=[frame(q)for q in ALL if q[0]==g]
    h=min(v.shape[-1]for _,_,v in data)
    ids=Counter(i for i,_,_ in data)
    p=len(ids)
    r=np.random.default_rng([768,list(dict.fromkeys(j[0]for j in ALL)).index(g)])
    sim=np.zeros((len(MODELS),2,SIM,h+1),float)
    costs=np.zeros(5,float)
    lst={k:np.zeros((len(MODELS),p,h+1))for k in ['truth','bias','naive','adjust']}
    end_mse=np.zeros((len(MODELS),2))
    lengths=[];record=[]
    for i,end,paths in data:
        n,t=paths.shape[1:];m=(n+4)//5
        a=list(ids).index(i);w=1/ids[i]
        lengths.append(t)
        # First record a fixed-size random subset, independent of all responses.
        idx=r.random((SIM,n)).argpartition(m-1,axis=1)[:,:m]
        prob=np.zeros((SIM,n),float)
        prob[np.arange(SIM)[:,None],idx]=1/m
        prob-=1/n
        costs+=[n,m,n*t,end.sum(),end.sum()+m/n*(n*t-end.sum())]
        for j,stream in enumerate(paths):
            held=freeze(stream,end)
            x=np.column_stack([stream[:,:h],stream[:,-1]])
            z=np.column_stack([held[:,:h],held[:,-1]])
            lst['truth'][j,a]+=w*x.mean(0)
            lst['bias'][j,a]+=w*(z-x).mean(0)
            for k,(ref,q)in enumerate([('naive',x),('adjust',x-z)]):
                term=(1.-m/n)/m
                lst[ref][j,a]+=w**2*term*q.var(axis=0,ddof=1)
                end_mse[j,k]+=w**2*term*q[:,:h].mean(1).var(ddof=1)/p**2
                sim[j,k]+=w*(prob@q)/p
            # Check against the implementation used in S767.
            q=audit_moments(stream,end,m)
            np.testing.assert_allclose(q['existing'][:h],z.mean(0)[:h])
    assert len(lengths)==len(data)
    steps=[]
    for j,method in enumerate(MODELS):
        t,bias,raw,adjust=[lst[k][j] for k in ['truth','bias','naive','adjust']]
        full=t.mean(0);error=bias.mean(0)
        naive=raw.sum(0)/p**2;adj=adjust.sum(0)/p**2
        u=sim[j,:,:,:h]
        c=boot(bias[:,:h],raw[:,:h],adjust[:,:h],[768,j,p,len(data),h])
        avg=np.mean(u*u,axis=(1,2));mc=np.std(np.mean(u*u,axis=2),axis=1,ddof=1)/np.sqrt(SIM)
        for k,v in enumerate([naive[:h],adj[:h]]):
            if abs(v.mean()-avg[k])>9*mc[k]+1.e-13:raise ValueError('Simulation moment check')
        entry=dict(panel=g,method=method,people=p,histories=len(data),
           shortest=h,longest=max(lengths),commands=int(costs[0]),m=int(costs[1]),
           full_scores=int(costs[2]),stopped_scores=int(costs[3]),audit_scores=costs[4],
           full_cost=costs[4]/costs[2],original_cost=costs[3]/costs[2],
           mean=full[:h].mean(),frozen=(full+error)[:h].mean(),signed=error[:h].mean(),
           final=full[-1],final_frozen=(full+error)[-1],
           plain=naive[:h].mean(),adjusted=adj[:h].mean(),uncorrected=(error[:h]**2).mean(),
           plain_final=naive[-1],adjusted_final=adj[-1],uncorrected_final=error[-1]**2,
           plain_average=end_mse[j,0],adjusted_average=end_mse[j,1],
           uncorrected_average=error[:h].mean()**2,draws=SIM,simulated_plain=avg[0],
           simulated_adjusted=avg[1],mc_plain=mc[0],mc_adjusted=mc[1],
           plain_lo=c[0,0],plain_hi=c[1,0],frozen_lo=c[0,1],frozen_hi=c[1,1])
        for f in ['plain','adjusted','uncorrected']:entry['rmse_'+f]=np.sqrt(entry[f])
        record.append(entry)
        for v in range(h):
            steps.append(dict(panel=g,method=method,step=v+1,all_observed=full[v],
                frozen=full[v]+error[v],plain_variance=naive[v],adjusted_variance=adj[v]))
    from rotation_decomposition import save
    save(SAVE/(g+'.npz'),methods=MODELS,**lst,lengths=lengths,draws=SIM)
    return record,steps


def main():
    seal()
    assert files(OUT)==pd.read_csv(ROOT/'results/S766/seal.csv').to_dict('records')[0]
    with ProcessPoolExecutor(3)as pool:out=list(pool.map(one,sorted({j[0]for j in ALL})))
    data=[r for a,_ in out for r in a]
    series=[s for _,a in out for s in a]
    tab(768,'design',data);tab(768,'curves',series);tab(768,'readout',[digest(list(SAVE.glob('*.npz')))])
    t=pd.DataFrame(data)
    print(t[t.method=='unit_oas'][['panel','people','shortest','longest','full_cost','original_cost',
          'mean','signed','rmse_plain','rmse_adjusted','rmse_uncorrected','plain_lo','plain_hi',
          'frozen_lo','frozen_hi']].round(6).to_string(index=False))


if __name__=='__main__':main()
