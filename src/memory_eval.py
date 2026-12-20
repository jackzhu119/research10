"""Fit a physical exposure length on other participants' run 2 motion. Evaluate run 3."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from memory_law import timeline,route,profiles,identify,histories,AGES,INIT
from movement_blocks import blocks
from continuous_clock import mapping,signflip
from state_change import measure
from terminal_order import choices
from stats_common import describe,holm

def observations(b,r):
    x=[w.astype(float)@mapping().T for w in b.steps]
    sd=np.concatenate([a for a,j in zip(x,b.run,strict=True) if j==1]).std(axis=0)
    ix=np.flatnonzero(b.run==r)
    g,z,_=np.stack([measure(x[i],b.points[i])[1] for i in ix]).transpose(1,0,2)
    return x,sd,ix,g,z,timeline(x,b.run,b.command,b.n)

def calibrate(job):
    base,ds,p=job
    errors=[]
    for b in blocks(base,ds,[p]):
        x,sd,ix,g,z,t=observations(b,2)
        errors.append(profiles(t,ix,z,sd,route(ds)))
    paired=[np.concatenate(v) for v in zip(*errors,strict=True)]
    assert all(len(q)>0 for q in paired)
    return (ds,p),np.stack([[fn(v,axis=0) for v in paired] for fn in (np.mean,np.median)]),np.array(list(map(len,paired)))

def estimates(jobs):
    out={};curves=[];minima=[];folds=[]
    for ds in ('Stieger','Wang'):
        keys=[q for q in jobs if q[0][0]==ds]
        a=np.stack([v for k,v,n in keys]);counts=np.stack([n for k,v,n in keys])
        avg=a.mean(axis=0)
        for q,stat in enumerate(['L1','median']):
            for j,label in enumerate(['X','Y','joint']):
                loss=avg[q,j] if j<2 else avg[q].mean(0)
                n=counts[:,j].sum() if j<2 else counts.sum()
                for r,init in enumerate(INIT):
                    z=loss[r]
                    best=z==z.min()
                    tag=dict(dataset=ds,metric=stat,axis=label,init=init)
                    minima.append(dict(**tag,people=len(a),levels=n,first=AGES[best].min(),last=AGES[best].max(),
                                  ties=sum(best),minimum=z.min(),at750=z[750-4],overall=z.min()==loss.min()))
                    curves.append(pd.DataFrame({**tag,'age':AGES,'error':z}))
        for i,(k,_,_) in enumerate(keys):
            loss=np.delete(a,i,axis=0).mean(axis=0)[0].mean(axis=0)
            init,m,best=identify(loss)
            out[k]=(m,init)
            folds.append(dict(dataset=ds,init=init,age=m,ties=int((loss==best).sum()),value=best))
    d=pd.DataFrame(folds).groupby(['dataset','init','age']).agg(people=('ties','size'),max_ties=('ties','max'),value=('value','mean')).reset_index()
    return out,dict(profiles=pd.concat(curves,ignore_index=True),minima=pd.DataFrame(minima),folds=d)

def test(job):
    base,ds,p,m,init=job
    scores=[];quality=[]
    for b in blocks(base,ds,[p]):
        x,sd,ix,g,z,t=observations(b,3)
        data=histories(t,ix,3,ds,m,init)
        total=np.stack([x[i].sum(0) for i in ix])
        count=np.maximum(b.n[ix]-3,0)[:,None]
        env=dict(dataset=ds,person=p,visit=b.visit,block=b.block)
        edge=b.actual[ix]
        for name,(mom,carry,missing) in data.items():
            mu=mom[:,:,0]
            sigma=np.sqrt(mom[:,:,1]-mu**2)
            end=(total-count*mu)/sigma
            assert np.isfinite(end).all()
            out=choices(end)
            correct=100*out[np.arange(len(ix)),np.maximum(0,edge-1)]
            scores.append(pd.DataFrame(dict(**env,model=name,edge=edge,short=count[:,0]==0,
                cmd=b.command[ix],correct=np.where(edge>0,correct,np.nan),fallback=missing.any(1),
                carry=carry.any(1),tied=(out>0).sum(1)>1)))
            gain=np.log(np.where(g>0,g,np.nan)*sigma)
            for j,ax in enumerate('XY'):
                dev=abs(gain[:,j]-np.nanmedian(gain[:,j]))
                quality.append(pd.DataFrame(dict(**env,model=name,axis=ax,zero=abs(z[:,j]-mu[:,j])/sd[j],
                                      scale=np.exp(gain[:,j]),gain_dev=dev)))
    return pd.concat(scores,ignore_index=True),pd.concat(quality,ignore_index=True)

def summarize(data):
    score,fit=(pd.concat(g,ignore_index=True) for g in zip(*data,strict=True))
    tests=[];scores=[];quality=[]
    for (ds,name,ax),d in fit.groupby(['dataset','model','axis']):
        stats=d.groupby('person')[['zero','scale','gain_dev']].median()
        quality.append(dict(dataset=ds,model=name,axis=ax,people=len(stats),measured=d.zero.notna().sum(),
                            zero=stats.zero.mean(),scale=stats.scale.mean(),log_gain_mad=stats.gain_dev.mean()))
    for ds,d in score.groupby('dataset'):
        for name,s in d.groupby('model'):
            a=s[s.edge>0]
            valid=a.groupby('person').correct.mean()
            misses=a[a.edge!=a.cmd].groupby('person').correct.mean()
            n=s[s.edge!=0].groupby('person').size()
            lo=a.groupby('person').correct.sum()/n
            hi=lo+100*(1-a.groupby('person').size()/n)
            scores.append(dict(dataset=ds,model=name,people=len(valid),trials=len(s),known=len(a),unknown=sum(s.edge<0),
                            short=sum(s.short),tied=s.tied.sum(),carry=s.carry.sum(),fallback=s.fallback.sum(),
                            correct=valid.mean(),minimum=valid.min(),maximum=valid.max(),misses=misses.mean(),
                            lower=lo.mean(),upper=hi.mean()))
        a=d[d.edge>0].groupby(['person','model']).correct.mean().unstack()
        for base in a.columns.drop('learned'):
            x=a.learned-a[base]
            tests.append(dict(dataset=ds,model='learned',base=base,primary=ds=='Wang' and base in ['750','P','swapped'],
                     exact=signflip(x) if ds=='Wang' else np.nan,**describe(x)))
    tests=pd.DataFrame(tests)
    assert tests.primary.sum()==3
    tests.loc[tests.primary,'holm']=holm(tests.loc[tests.primary,'exact'])
    return dict(scores=pd.DataFrame(scores),measurement=pd.DataFrame(quality),tests=tests)

def run(base,dest,workers):
    jobs=[(base,ds,p) for ds,n in [('Stieger',62),('Wang',8)] for p in range(1,n+1)]
    dest.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        par,out=estimates(list(pool.map(calibrate,jobs)))
        tasks=[(*job,*par[job[1:]]) for job in jobs]
        out.update(summarize(pool.map(test,tasks)))
    for name,d in out.items():d.to_csv(dest/(name+'.csv'),index=False)
    print(out['minima'].query("axis=='joint' or metric=='L1' and overall").round(6).to_string(index=False))
    print(out['folds'].round(5).to_string(index=False))
    print(out['scores'].round(4).to_string(index=False))
    print(out['measurement'].round(5).to_string(index=False))
    print(out['tests'][['dataset','base','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
