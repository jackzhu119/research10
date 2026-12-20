"""S84. First-passage test inside a native, right-truncated stream."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from repr_blocks import READERS,jobs
from occupancy import rolling
from startup_moments import location_scale,Buffer
from memory_boundary import law
from contact_fast import native,batch
from stats_common import describe,holm
from shin_source import source,parse
from shin_signal import packets
from shin_validation import setup,settings,jobs as shin_jobs

KEY=['dataset','person','axis','task','occupancy','method']
FIELDS=['n','usable','hit','reach','wrong','timeout','duration','exact','correct','reached_correct','error_exact',
        'cap_exact','premature','censored','wrong_code','exposure']

def counts(y,u,n,pred,used,occ,task,person,dataset,axis,method):
    side,tick=pred.T
    complete=(tick==n)
    exact=complete&(side==u)
    wrong=(u>0)&(u!=y)
    assert np.all((tick<=n)&(tick!=0))
    partial=(side<0)&used
    early=(tick>0)&(tick<n)
    bad=(side!=u)&complete
    assert np.all(exact.astype(int)+partial+early+bad+~used==1)
    return pd.DataFrame(dict(dataset=dataset,person=person,axis=axis,task=task,occupancy=occ,method=method,
       n=1,usable=used,hit=u==y,reach=u>0,wrong=wrong,timeout=u==0,duration=complete,exact=exact,
       correct=side==u,reached_correct=(u>0)&(side==u),error_exact=wrong&exact,
       cap_exact=(u==0)&exact,premature=early,censored=partial,wrong_code=bad,exposure=n))

def simulate(x,mom,occ,y,u,n,task,p,ds,ax,cap,step=.04,fb=3.):
    methods=[('pending',1,'disk',fb),('ordinary',0,'disk',fb),('pooled',5,'disk',fb)]
    if x[0].shape[1]==2:methods.extend([('square',1,'square',fb),('wall',1,'wall',fb)])
    if cap==226:methods.append(('rescaled',1,'disk',1.5*fb))
    mu,sd=location_scale(mom)
    common=np.isfinite(sd[:,:,[0,1,5]]).all((1,2))
    z=np.concatenate([v for ok,v in zip(common,x,strict=True) if ok])
    ix=np.repeat(np.flatnonzero(common),n[common])
    out=[]
    for name,k,geo,T in methods:
        velocities=(z-mu[ix,:,k])/sd[ix,:,k]
        pred=np.full((len(y),2),-1,int)
        pred[common]=batch(velocities,n[common],step=step,feedback=T,cap=cap,geometry=geo)
        out.append(counts(y,u,n,pred,common,occ,task,p,ds,ax,name))
    return out

def collect(job):
    base,ds,p,fb=job;rows=[]
    for b in READERS[ds](base,p):
        rep,rule=law(b);a=b.project(rep)
        mom,count=rolling(a,rule)
        ix=np.flatnonzero(a.run>=2)
        assert count[ix].min()>0
        occ=np.where(count[ix].min((1,2))<rule[2],'partial','full')
        rows.extend(simulate([a.x[i] for i in ix],mom[ix],occ,b.command[ix],b.actual[ix],b.n[ix],
                             b.task,p,ds,b.axis,b.cap,fb=fb))
    return pd.concat(rows,ignore_index=True).groupby(KEY)[FIELDS].sum().reset_index()

def shin(job):
    p,k,raw,h=job;d=parse(raw);setup(d)
    width,T=settings(d);m=int(width/.128)
    x=packets(d.signal,d.begin,d.end)
    buf=Buffer(m);rows=[];states=[]
    for a,y in zip(x,d.command,strict=True):
        states.append('full' if min(buf.size())==m else 'partial')
        rows.append(buf.mean())
        buf.update(y,a)
    v=simulate([a[:,None] for a in x[1:]],np.array(rows)[1:,None],np.array(states[1:]),
             d.command[1:],d.edge[1:],(d.end-d.begin)[1:],k[:2],p,'Shin','LR',47,.128,T)
    return pd.concat(v,ignore_index=True).groupby(KEY)[FIELDS].sum().reset_index()

def summary(t):
    scores=[];tests=[]
    for (ds,ax),part in t.groupby(['dataset','axis']):
        for prog,g in [('all',part)]+(list(part.groupby('task')) if part.task.nunique()>1 else []):
            for state,h in [('all',g)]+list(g.groupby('occupancy')):
                z=h.groupby(['person','method'])[FIELDS].sum()
                tags=dict(dataset=ds,axis=ax,task=prog,occupancy=state)
                for method in z.index.get_level_values(1).unique():
                    v=z.xs(method,level=1)
                    metrics={k:100*(v[k]/v.n).mean() for k in ['exact','correct','duration','premature','censored','wrong_code']}
                    for k,col in [('reached_correct','reach'),('error_exact','wrong'),('cap_exact','timeout')]:
                        metrics[k]=100*(v[k]/v[col].replace(0,np.nan)).mean()
                    scores.append(dict(**tags,method=method,people=len(v),**v.sum().to_dict(),
                                       **{k+'_pct':a for k,a in metrics.items()}))
                if prog!='all':continue
                q=100*(z.exact/z.n).unstack()
                for mode in q.columns.drop('pending'):
                    a=(q.pending-q[mode]).dropna()
                    if len(a)<2:continue
                    primary=state=='all' and mode=='ordinary' and (ds=='Stieger' or (ds=='Forenzo' and ax=='2D'))
                    tests.append(dict(**tags,control=mode,primary=primary,**describe(a)))
    test=pd.DataFrame(tests)
    assert test.primary.sum()==4
    test.loc[test.primary,'holm']=holm(test.loc[test.primary,'p'])
    return dict(scores=pd.DataFrame(scores),changes=test)

def run(base,folder,dest,threads,mode="S84"):
    fb={"S84":3.,"S85":1.5}[mode]
    native();path,_=source(folder)
    with ProcessPoolExecutor(max_workers=threads) as pool:
        results=list(pool.map(collect,[(*j,fb) for j in jobs(base) if j[1]!='Wang']))
        results.extend(pool.map(shin,[j for j in shin_jobs(path,range(3,11)) if j[1][:2] in ['BW','CV']]))
    out=summary(pd.concat(results,ignore_index=True))
    dest.mkdir(exist_ok=True,parents=True)
    for k,v in out.items():v.to_csv(dest/(k+'.csv'),index=False)
    print(out['scores'].query("task=='all' and occupancy=='all'")[
      ['dataset','axis','method','n','usable','exact_pct','correct_pct','premature_pct','censored_pct','error_exact_pct','cap_exact_pct']].round(3).to_string(index=False))
    print(out['changes'].query("primary")[['dataset','axis','n','estimate','lo','hi','positive','holm']].round(6).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]),*sys.argv[5:])
