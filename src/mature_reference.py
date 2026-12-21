"""S122. Test sign-free state approximation beyond startup."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from marginal_reference import Marginal,Pool,normalize
from marginal_eval import blocks,bounds,first_units
from direct_blocks import StreamBlock
from direct_validation import modes,affine
from memory_boundary import law
from repr_blocks import kim
from native_signal import DEFAULT
from contact_fast import batch,native
from stats_common import describe,holm
from shin_source import source
from shin_validation import jobs
from transfer_audit import extract

def policy(packets,run,axes,initial,route,L,method):
    """No sign argument. Only an active axis and indication of a boundary are observed."""
    if method not in ('pool','marginal') or route not in ('H','HV','HH'):raise ValueError('Bad configuration')
    d=len(route);records=[];initial=initial[:d]
    new=lambda:Pool(2*L,initial) if method=='pool' else Marginal(2,L,initial)
    active=np.array(['HV'.index(k) for k in route])
    banks=[new() for _ in range(d)];previous=run[0]
    for x,r,a in zip(packets,run,axes,strict=True):
        if not 0<=a<d:raise ValueError('Bad axis')
        if method=='marginal' and r!=previous:
            for b in banks:b.finish_group()
        m=np.stack([b.moments() for b in banks])
        records.append(m[active,np.arange(d)])
        banks[a].consume(x)
        previous=r
    return normalize(np.stack(records),initial)

def maturity(labels,n,route,L):
    """Descriptive support only. Both signed bins filled under uninterrupted exposure."""
    count=np.zeros(4,int);events=[]
    for y,h in zip(labels,n,strict=True):
        events.append([min(count[:2] if g=='H' else count[2:])>=L for g in route])
        count[y-1]+=h
    return np.array(events)

def matched(y,d):
    q=len(y)//d
    if not q:return 0,0
    x=y[:d*q].reshape(-1,d)
    return q,int((np.sort(x,axis=1)!=np.arange(1,d+1)).any(1).sum())

def model(b):
    a=b.active
    bank,indices=modes(a,b.route)
    choice=indices['prefix']
    mu,sd=affine(bank,choice)
    init=b.initial[:a.dim]
    # Initial calibration in S105 is only required before the first relevant update.
    empty=bank[0].empty
    mu=np.where(empty,init[:,0],mu);sd=np.where(empty,init[:,1],sd)
    return np.stack([mu,sd],-1)

def evaluate(b):
    a=b.active;label=b.dataset
    if label=='Kim' and b.visit==1 and b.group==1:label='Kim_practice'
    raw=np.concatenate(a.x);x=raw[np.r_[0,a.n.cumsum()[:-1]]]
    ref=model(b);truth=first_units(x,ref)
    age=maturity(a.command,a.n,b.route,750)
    result=[];strata=[];check=[]
    for r in [1,2,3]:
        z=a.run==r;q,miss=matched(a.command[z],a.dim*2)
        check.append(dict(dataset=label,axis=b.axis,run=r,records=1,events=z.sum(),packets=q,
             interrupted=miss,unpaired=z.sum()-q*2*a.dim))
    for kind in ('pool','marginal'):
        theta,bad=policy(a.x,a.run,(a.command-1)//2,b.initial,b.route,750,kind)
        u=np.repeat(theta,a.n,axis=0)
        pred=batch((raw-u[:,:,0])/u[:,:,1],a.n,feedback=1.5)
        val=bounds(pred,b.actual,a.command,a.n)
        coord=first_units(x,theta)
        err={'modeled':abs(coord-truth)}
        if b.positions is not None:
            measured=np.array([f[0] for f in b.positions])
            assert np.isfinite(measured).all()
            err['measured']=abs(np.floor(coord)-measured)
        for r in [1,2,3]:
            z=a.run==r
            tag=dict(dataset=label,axis=b.axis,person=b.person,run=r,method=kind)
            for evidence,loss in err.items():
                result.append(dict(**tag,evidence=evidence,events=z.sum(),absolute=loss[z].mean(1).sum(),
                     singular=bad[z].sum(),**{k:v[z].sum() for k,v in val.items()}))
                for j in range(a.dim):
                    for state in (False,True):
                        idx=z&(age[:,j]==state)
                        if not idx.any():continue
                        strata.append(dict(**tag,evidence=evidence,coordinate=j,mature=state,
                               events=idx.sum(),absolute=loss[idx,j].sum()))
    return result,strata,check

def hardware(path,p):
    seen=set();out=[]
    for src in jobs(path,[p]):
        h=src[3]
        if h in seen:continue
        seen.add(h)
        _,key,_,d,x,L,T,start,_=extract(src)
        if start[1]:continue
        y=d.command
        z=[w[:,None] for w in x];first=np.array([a[0] for a in x])
        assert all(len(a)>0 for a in d.positions)
        screen=np.array([a[0] for a in d.positions])
        run=np.ones(len(x),int)
        age=maturity(y,np.array(list(map(len,x))),'H',L)[:,0]
        q,miss=matched(y,2)
        tag=dict(dataset='Shin',axis='LR',run=1)
        check=[dict(**tag,records=1,events=len(y),packets=q,interrupted=miss,unpaired=len(y)-2*q)]
        out1=[];out2=[]
        for kind in ('pool','marginal'):
            v,bad=policy(z,run,np.zeros_like(y),np.array([[0.,1.]]),'H',L,kind)
            u=(first-v[:,0,0])/v[:,0,1]
            cursor=np.floor(np.clip(2047.5+2047.5*.128/T*u,204.75,3890.25))
            loss=abs(cursor-screen);ix=np.arange(len(y))>=2
            info=dict(**tag,person=p,method=kind,evidence='measured')
            out1.append(dict(**info,events=ix.sum(),absolute=loss[ix].sum(),singular=bad[ix].sum()))
            for state in (False,True):
                sel=ix&(age==state)
                if sel.any():out2.append(dict(**info,coordinate=0,mature=state,events=sel.sum(),absolute=loss[sel].sum()))
        out.append((out1,out2,check))
    return out

def unit(job):
    base,stg,fer,path,ds,p=job
    if ds=='Shin':return hardware(path,p)
    if ds=='Kim':
        return [evaluate(StreamBlock('Kim',p,b.visit,b.group,b.axis,b.task,'H',b.project(law(b)[0]),b.actual,DEFAULT))
                 for b in kim(base,p)]
    return [evaluate(b) for b in blocks(stg,fer,ds,p)]

def summarize(t,q,check,dest):
    dest.mkdir(parents=True,exist_ok=True)
    keys=['dataset','axis','run']
    w=check.groupby(keys).sum()
    w.to_csv(dest/'schedules.csv')
    print(w.groupby('dataset').sum().to_string())
    results=[]
    for label,table,fields in [('estimates',t,[]),('maturity',q,['coordinate','mature'])]:
        group=keys+['evidence',*fields]
        x=table.groupby(group+['method','person']).sum(numeric_only=True,min_count=1)
        s=x.groupby(level=group+['method']).sum(min_count=1)
        s['people']=x.groupby(level=group+['method']).size()
        for k in x:
            if k!='events':s['mean_'+k]=(x[k]/x.events).groupby(level=group+['method']).mean()
        s.to_csv(dest/(label+'.csv'))
        if label=='maturity':
            u=x.reset_index()
            # combine all runs by person and coordinate support
            z=u.groupby(['dataset','axis','coordinate','evidence','mature','method','person'])[['absolute','events']].sum()
            a=(z.absolute/z.events).unstack('method')
            a['delta']=a.pool-a.marginal
            v=a.groupby(level=list(range(5))).mean()
            v['people']=a.groupby(level=list(range(5))).size()
            v.to_csv(dest/'by_age.csv')
            print(v.reset_index().query("mature & (evidence=='measured' | dataset!='Stieger')").round(4).to_string(index=False))
        else:
            for (ds,axis,r,ev),g in x.reset_index().groupby(group):
                main=(ds=='Shin' or r==3 and ds!='Kim_practice') and (ev=='measured' if ds=='Stieger' else True)
                a=g.pivot(index='person',columns='method',values=['absolute','events'])
                gap=a.absolute/a.events
                effects=describe(gap.pool-gap.marginal)
                results.append(dict(dataset=ds,axis=axis,run=r,evidence=ev,primary=main,
                    events=a.events.pool.sum(),pool=gap.pool.mean(),marginal=gap.marginal.mean(),**effects))
    test=pd.DataFrame(results)
    main=test.primary;assert main.sum()==9
    test.loc[main,'holm']=holm(test.loc[main,'p'])
    test.loc[main,'holm_sign']=holm(test.loc[main,'sign_p'])
    test.to_csv(dest/'contrasts.csv',index=False)
    print(test[main][['dataset','axis','evidence','n','events','pool','marginal','estimate','lo','hi','positive','holm','holm_sign']].round(5).to_string(index=False))

def run(base,stg,fer,folder,tmp,dest,workers):
    native()
    path,_=source(folder)
    j=[(base,stg,fer,path,ds,p) for ds,n in [('Stieger',62),('Forenzo',25),('Kim',37),('Shin',10)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:
        results=[z for part in pool.map(unit,j) for z in part]
    assert len(results)==3588+475+280+83, len(results)
    t,q,r=[pd.DataFrame([sub for part in group for sub in part]) for group in zip(*results,strict=True)]
    tmp.mkdir(exist_ok=True,parents=True)
    for k,v in [('late',t),('occupancy',q),('starts',r)]:v.to_csv(tmp/(k+'.csv.gz'),index=False)
    summarize(t,q,r,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:7]),int(sys.argv[7]))
