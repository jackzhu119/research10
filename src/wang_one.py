"""Can actual signed movements distinguish one-axis clocks from the two-axis law?"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from clock_exit import Epochs,models,displacements
from memory_law import profiles,identify,AGES,INIT
from state_change import measure
from external_eval import packets
from public_files import ROOT
from continuous_clock import signflip
from stats_common import describe,holm
from controller import MAPS

def data(base):
    a=pd.read_csv(ROOT/'results/S31/source/wang.csv')
    a=a[a.axis.isin(['LR','UD'])&(a.use=='candidate')]
    for (p,v,ax),s in a.groupby(['person','visit','axis']):
        w=np.array(MAPS['MI'])[['LR','UD'].index(ax),:,None]
        for j,g in enumerate(np.split(s.sort_values('run').index.to_numpy(),2)):
            trials=[];paths=[];run=[]
            for r,z in enumerate(s.loc[g].itertuples(),1):
                assert z.run==3*j+r and z.gaps==0
                f=base/'wang'/Path(z.source).with_suffix('.npz').name
                chunk=packets(f)
                with np.load(f) as q:
                    assert q['axis']==ax and q['xy'].shape[2]==1
                    paths.extend([np.vstack([np.zeros((1,1)),x[:t['n']-1]]) for x,t in zip(q['xy'],chunk,strict=True)])
                trials+=chunk;run.extend([r]*len(chunk))
            n,y,u=[np.array([z[k] for z in trials]) for k in ('n','y','u')]
            x=[z['amp']@w for z in trials]
            yield ax,p,v,j,Epochs(np.array(run),y,n,x,3,1),paths,u

def readings(a,paths,r):
    ix=np.flatnonzero(a.run==r)
    sd=np.concatenate([x for s,x in zip(a.run,a.x,strict=True) if s==1]).std()
    v=[measure(a.x[i].repeat(2,axis=1),paths[i].repeat(2,axis=1)) for i in ix]
    g,z,rms=np.array([b[1][:,0] for b in v]).T
    split=np.array([b[2][0,0] for b in v])
    return ix,sd,g,z,rms,split

def fit(errors):
    curves=[];mins=[];folds=[];law={}
    for ax in ['LR','UD']:
        x={p:np.concatenate(errors[(ax,p)]) for p in range(1,9)}
        stats=np.stack([[f(e,axis=0) for f in [np.mean,np.median]] for e in x.values()])
        for k,name in enumerate(['L1','median']):
            cost=stats[:,k].mean(0)
            for j,init in enumerate(INIT):
                m=cost[j];best=m==m.min()
                tag=dict(axis=ax,metric=name,init=init)
                curves.append(pd.DataFrame({**tag,'age':AGES,'error':m}))
                mins.append(dict(**tag,levels=sum(map(len,x.values())),first=AGES[best].min(),last=AGES[best].max(),
                   ties=best.sum(),minimum=m.min(),at250=m[246],at750=m[746],overall=m.min()==cost.min()))
        for i,p in enumerate(x):
            init,m,val=identify(np.delete(stats[:,0],i,axis=0).mean(0))
            law[ax,p]=(init,'H',m)
            folds.append(dict(axis=ax,init=init,age=m))
    d=pd.DataFrame(folds).groupby(['axis','init','age']).size().reset_index(name='folds')
    return law,dict(profiles=pd.concat(curves,ignore_index=True),minima=pd.DataFrame(mins),folds=d)

def evaluate(key,a,paths,u,law):
    ax,p,v,j=key
    ix,sd,g,z,rms,split=readings(a,paths,3)
    lengths=np.array([(a.n[ix]*(a.command[ix]==c)) for c in (1,2)]).T
    age=lengths.cumsum(axis=0)-lengths
    available=np.array([(np.maximum(a.n[ix]-3,0)*(a.command[ix]==c)) for c in (1,2)]).T
    supported=((available.cumsum(0)-available)>0).all(1)
    allfresh=int(a.n.sum()+1)
    rules={'fit':law,'fresh250':('fresh','H',250),'fresh750':('fresh','H',750),
           'full':('fresh','H',allfresh),'carry750':('carry','H',750)}
    order,table=models(a,rules)
    np.testing.assert_array_equal(order,ix)
    rows=[]
    for name,m in table.items():
        mu,m2=m[:,0].T
        delta=displacements(a,ix,m)[:,0]
        correct=50+50*np.sign(delta)*np.where(u[ix]==1,1,-1)
        lg=np.log(np.where(g>0,g,np.nan)*np.sqrt(m2-mu**2))
        rows.append(pd.DataFrame(dict(axis=ax,person=p,visit=v,block=j,model=name,all=True,both=supported,
           any250=supported&(age.max(1)>250),both250=supported&(age.min(1)>250),
           any750=supported&(age.max(1)>750),both750=supported&(age.min(1)>750),restart=supported&(age.min(1)<750),
           measurable=np.isfinite(z),rms=rms,positive=g>0,split=split/sd,err=abs(z-mu)/sd,
           gain_dev=abs(lg-np.nanmedian(lg)),correct=np.where(u[ix]>0,correct,np.nan))))
    return pd.concat(rows,ignore_index=True)

def summarize(d):
    coverage=[];scores=[];tests=[]
    for ax,g in d.groupby('axis'):
        for group in ['all','both','any250','both250','any750','both750','restart']:
            s=g[g[group]];t=s[s.model=='fit'];q=t[t.measurable]
            tag=dict(axis=ax,support=group)
            coverage.append(dict(**tag,trials=len(t),measured=len(q),people=q.person.nunique(),split_count=q.split.notna().sum(),
                      rms=q.groupby('person').rms.median().mean(),split=q.groupby('person').split.median().mean()))
            for label,v in s.groupby('model'):
                err=v.groupby('person')[['err','gain_dev']].median()
                scores.append(dict(**tag,model=label,zero=err.err.mean(),log_gain_mad=err.gain_dev.mean(),
                              reached=v.groupby('person').correct.mean().mean(),known=v.correct.notna().sum()))
            if group not in ('any250','any750','restart'):continue
            name={'any250':'fresh250','any750':'full','restart':'carry750'}[group]
            mat=s.groupby(['person','model']).err.median().unstack()
            x=(mat[name]-mat.fresh750).dropna()
            if len(x)>=2:tests.append(dict(**tag,alternative=name,primary=group!='any750',exact=signflip(x),**describe(x)))
    e=pd.DataFrame(tests);assert e.primary.sum()==4
    e.loc[e.primary,'holm']=holm(e.loc[e.primary,'exact'])
    return dict(coverage=pd.DataFrame(coverage),scores=pd.DataFrame(scores),tests=e)

def run(base,dest):
    saved=[];errors={}
    for ax,p,v,j,a,paths,u in data(base):
        ix,sd,g,z,rms,split=readings(a,paths,2)
        err=profiles(a.events(),ix,z[:,None].repeat(2,1),np.full(2,sd),[0,0])[0]
        errors.setdefault((ax,p),[]).append(err)
        saved.append(((ax,p,v,j),a,paths,u))
    law,out=fit(errors)
    d=pd.concat([evaluate(key,a,paths,u,law[key[:2]]) for key,a,paths,u in saved],ignore_index=True)
    out.update(summarize(d))
    dest.mkdir(exist_ok=True,parents=True)
    for name,g in out.items():g.to_csv(dest/(name+'.csv'),index=False)
    for name in ['minima','folds','coverage']:print(out[name].round(5).to_string(index=False))
    print(out['scores'].query("support=='all'").round(5).to_string(index=False))
    print(out['tests'][['axis','support','alternative','n','estimate','lo','hi','positive','holm']].round(6).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
