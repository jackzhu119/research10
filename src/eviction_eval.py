"""S131. Mature reference increments under natural, unpaired prompt orders."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from eviction import shifts,enclose,compatible,correct,relations
from fixed_observation import direct,tracks
from fixed_drive import rightward
from stats_common import describe,holm

def data(base,p,task):
    x=[];y=[]
    for r in {'MI':[4,8,12],'ME':[3,7,11]}[task]:
        with np.load(base/f'S{p:03}R{r:02}.npz') as v:
            x.append(rightward(v['amp']))
            y.append(v['code'][v['selected']]-1)
    return np.concatenate(x),np.concatenate(y)

def recover(x,display,lengths,first,L):
    """No label argument. Restrict motion access to the tested window."""
    if len(x)-first!=len(display) or len(lengths)!=len(display):raise ValueError('Bad window')
    prior=[]
    for a,d,l in zip(x[first:],display,lengths,strict=True):prior.append(enclose(a[:l],d[:l]))
    options=[]
    for j,(b,c) in enumerate(zip(prior,prior[1:])):
        t=first+j
        rows,change=shifts(x,t,L)
        m,both=compatible(b,c,change)
        options.append((t,rows,m,both,change))
    return prior,options

def assess(x,y,tail=10,L=750):
    N,n=x.shape;start=N-tail
    assert min(np.bincount(y[:start],minlength=2))*n>=L
    params=direct(x,y,L)
    mu,sd=params.T
    state=np.stack((mu,mu*mu+sd*sd),1)
    display,edge,length=tracks(x[start:],params[start:])
    output=[];links=[]
    for kind,nobs in [('prefix',length),('all',np.full(tail,n))]:
        boxes,options=recover(x,display,nobs,start,L)
        missed=[not box.contains(*par) for box,par in zip(boxes,params[start:],strict=True)]
        for method,k in [('mean',2),('both',3)]:
            singleton=[]
            for j,item in enumerate(options):
                t,rows,_,_,delta=item;ok=item[k];a,b=correct(y,t,n,L)
                truth=np.flatnonzero((rows==[a,b]).all(1));assert len(truth)==1
                pos=truth[0]
                residual=abs(delta[pos]-(state[t+1]-state[t]))
                if (residual/(1+abs(state[t+1])+abs(state[t]))).max()>1.e-10:raise ArithmeticError('Shift identity')
                single=ok.sum()==1
                if single:singleton.append((t,*rows[ok][0]))
                output.append(dict(observation=kind,model=method,trials=1,proposals=len(rows),kept=ok.sum(),
                    empty=int(not ok.any()),excluded=int(not ok[pos]),single=int(single),wrong=int(single and not ok[pos]),
                    unique=int(single and ok[pos]),later_lag=t-a,earlier_lag=t-b if b>=0 else 0,
                    unsupported=int(not np.isfinite(boxes[j].high_sd) or not np.isfinite(boxes[j+1].high_sd)),
                    box_failure=int(missed[j] or missed[j+1]),
                    residual=max(residual)))
            parent,relative=relations(N,singleton)
            _,freq=np.unique(parent,return_counts=True)
            known=parent[:,None]==parent
            implied=np.triu(known,k=1)
            difference=(relative[:,None]^relative)!=(y[:,None]^y)
            links.append(dict(observation=kind,model=method,records=N,components=len(freq),linked=N-len(freq),max_size=freq.max(),
                  all_pairs=N*(N-1)//2,relations=implied.sum(),wrong_relations=(implied&difference).sum(),
                  covered=(freq[freq>1]).sum(),link_errors=np.sum(relative!=(y^y[parent]))))
    return output,links

def unit(job):
    base,p,task=job
    x,y=data(base,p,task)
    assert len(x)>=36 and min(np.bincount(y))>=18
    return tuple([dict(task=task,person=p,**r) for r in k] for k in assess(x,y))

def summarize(t,r,dest):
    dest.mkdir(parents=True,exist_ok=True)
    keys=['task','observation','model']
    g=t.groupby(keys);a=g[['trials','proposals','kept','empty','excluded','single','wrong','unique','unsupported','box_failure']].sum()
    a['rate']=a.unique/a.trials;a['median_kept']=g.kept.median();a['max_kept']=g.kept.max()
    a['median_later_lag']=g.later_lag.median();a['median_earlier_lag']=g.earlier_lag.median()
    a['max_identity_error']=g.residual.max()
    a.to_csv(dest/'local.csv')
    print(a.round(5).to_string())
    s=r.drop(columns='person').groupby(keys).sum()
    s['mean_independent_links']=r.groupby(keys).linked.mean()
    s['mean_largest_component']=r.groupby(keys).max_size.mean()
    s.to_csv(dest/'relative.csv');print(s[['relations','wrong_relations','covered','link_errors','mean_independent_links','mean_largest_component']].round(3).to_string())
    stats=[]
    v=t[t.observation=='prefix'].groupby(['task','person','model']).unique.mean().unstack()
    for task,p in v.groupby(level=0):
        stats.append(dict(task=task,combined=p['both'].mean(),mean_only=p['mean'].mean(),**describe(p['both']-p['mean'])))
    s=pd.DataFrame(stats)
    s['holm']=holm(s.p);s['holm_sign']=holm(s.sign_p)
    s.to_csv(dest/'contrast.csv',index=False)
    print(s[['task','n','estimate','lo','hi','positive','holm','holm_sign']].to_string(index=False))
    assert not t.excluded.sum() and not t.box_failure.sum() and not r.wrong_relations.sum()

def run(base,temp,dest,workers):
    jobs=[(base,p,task) for p in range(1,110) for task in ('MI','ME')]
    with ProcessPoolExecutor(workers) as pool:
        arrays=zip(*pool.map(unit,jobs),strict=True)
        a,b=[pd.DataFrame([r for batch in t for r in batch]) for t in arrays]
    temp.mkdir(exist_ok=True,parents=True)
    a.to_csv(temp/'matches.csv.gz',index=False);b.to_csv(temp/'links.csv.gz',index=False)
    summarize(a,b,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
