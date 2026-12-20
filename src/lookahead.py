"""S29. Unlabelled calibration, continuous validation, and independent-stream forecasts."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from identify import stieger,forenzo,ROOT
from terminal_order import MODELS,trajectories,measurements,weights,costs,choices
from stats_common import describe,holm

STATES=('F','P','own','H')
def terminal_fit(calibration):
    """Only EEG-derived velocity and recorded lengths of run 2 are accepted."""
    info=measurements(calibration)
    stop=info['length']<151
    phi=costs(**{k:info[k] for k in ('peak','end','reversed','length')})
    w={k:weights(phi[k]) for k in ('terminal','order')}
    scale=np.median(info['end'][stop],axis=0) if stop.any() else None
    if scale is not None:assert np.all(np.isfinite(scale)&(scale>0))
    return w,scale

def labelled_controls(calibration,observed_edges):
    """Comparative analyses only. Never called to calculate the primary score."""
    d=np.stack([v.sum(axis=0) for v in calibration])
    index=(observed_edges>0)&np.array([len(v)<151 for v in calibration])
    y=observed_edges[index]
    a=d[index]
    k=d.shape[1]
    if len(a)<2:return {'directed':np.ones(k)/k,'label':np.ones(k)/k}
    projection=a[np.arange(len(y)),:,(y-1)//2]*np.where(y%2,1,-1)[:,None]
    a,b=np.triu_indices(len(y),1)
    denom=abs(projection[a])+abs(projection[b])
    loss=np.divide(abs(projection[a]-projection[b]),denom,out=np.zeros_like(denom),where=denom>0)
    acc=np.stack([choices(z)[:,u-1] for z,u in zip(d[index],y,strict=True)])
    return dict(directed=weights(loss.mean(0)),label=weights(-acc.mean(0)))

def actual(base,meta,events,y,u):
    path=base/'knots'/('V%02d'%meta['visit'])/('S%02d.npz'%meta['person'])
    with np.load(path) as a:
        k=a['keys'];ix=np.where(k[:,1]==3)[0]
        ix=np.split(ix,2)[meta['block']-1]
        z=a['points'][ix]-.5
    np.testing.assert_array_equal(k[ix,4],y)
    np.testing.assert_array_equal(k[ix,5],u)
    np.testing.assert_array_equal(k[ix,6],40*np.array(list(map(len,events))))
    return [z[i,1:len(v)+1] for i,v in enumerate(events)]

def reference_scale(cal):
    r=[np.max(np.abs(a[-1])) for a in cal if len(a)<151 and np.isfinite(a).all()]
    return np.median(r) if len(r) else None

def prefix_score(past,scale,w):
    """Score already-active trajectories. Pass exactly the available prefix."""
    radius=np.max(abs(np.sum(past,axis=0)),1)/scale
    speed=np.max(abs(np.mean(past[-5:],axis=0)),1)/scale
    out={k:radius@a for k,a in w.items()}
    out['speed']=speed@w['terminal']
    return out

def evaluate(base,item,with_xy):
    meta,x,y,u,start,ncal,maps=item
    held=start+ncal
    vel=list(trajectories(x,y,start))
    cal=vel[:ncal]
    w,scale=terminal_fit(cal)
    ix=maps.index(meta['task'])*len(MODELS)
    for name in STATES:
        w[name]=np.eye(len(maps)*len(MODELS))[ix+MODELS.index(name)]
    sup=labelled_controls(cal,u[start:held])
    trace=[];early=[];decision=[]
    if with_xy:
        paths=actual(base,meta,x,y,u)
        observed_scale=reference_scale(paths[start:held])
    for j,v in enumerate(vel[ncal:],held):
        row=dict(**meta,slot=j-held+1,edge=u[j],command=y[j],steps=len(v))
        for h,n in [('end',None),('1000',25)]:
            if n and len(v)<=n:continue
            z=choices(v[:n].sum(axis=0))
            for metric,target in [('reached',u[j]),('goal',y[j])]:
                if not target:continue
                decision.append(dict(**row,metric=metric,horizon=h,**{k:100*(a@z[:,target-1]) for k,a in {**w,**sup}.items()}))
        for n in (25,50):
            if len(v)<=n:continue
            row0=dict(**row,horizon=n*40,later=int(len(v)<=n+25),available=scale is not None)
            early.append(dict(**row0,**(prefix_score(v[:n],scale,w) if scale is not None else {})))
        if with_xy:
            target=paths[j]
            ok=np.isfinite(target).all(1)
            good=ok.any() and scale is not None and observed_scale is not None and observed_scale>0
            diag=dict(**row,valid=int(ok.sum()),complete=bool(ok.all()),usable=bool(good))
            if good:
                z=target[ok]/observed_scale
                pred=v.cumsum(axis=0)[ok]/scale[None,:,None]
                diag['zero']=np.sqrt((z**2).mean())
                for k,a in w.items():
                    delta=(pred*a[None,:,None]).sum(1)-z
                    diag[k]=np.sqrt((delta*delta).mean())
            trace.append(diag)
    elig=dict(**meta,run2=ncal,early=int(sum(len(v)<151 for v in cal)),early_no_edge=int(sum(len(v)<151 and e==0 for v,e in zip(cal,u[start:held]))),
              held=len(x)-held,valid_scale=scale is not None,valid_xy_scale=(observed_scale is not None and observed_scale>0) if with_xy else False,
              terminal_ties=int((w['terminal']>0).sum()),label_ties=int((sup['label']>0).sum()),directed_ties=int((sup['directed']>0).sum()))
    return elig,trace,early,decision

def score_independent(events,stieger_data):
    # Opposite future statuses, no sharing a rolling reference history.
    cols=['terminal','order','speed',*STATES]
    tags=['person','task','command','horizon']
    if stieger_data:tags.append('visit')
    stream='block' if stieger_data else 'visit'
    b=events[events.available]
    left=b[b.later==1];right=b[b.later==0]
    z=left.merge(right,on=tags,suffixes=('','_other'),how='inner')
    z=z[z[stream]!=z[stream+'_other']].copy()
    assert np.all(z.steps>z.horizon/40) and np.all(z.steps_other>(z.horizon/40+25))
    for k in cols:
        assert z[k].notna().all()
        z[k]=50+50*np.sign(z[k]-z[k+'_other'])
    return z

def analyze(base,dest,generator,cohort):
    dest.mkdir(exist_ok=True,parents=True)
    stg=cohort!='Forenzo'
    primary=cohort=='V1-4'
    counts=[];trials=[];future=[];edge=[]
    for item in generator:
        c,a,b,d=evaluate(base,item,stg)
        counts.append(c);trials.extend(a);future.extend(b);edge.extend(d)
    e=pd.DataFrame(counts)
    e.groupby('task').agg(people=('person','nunique'),blocks=('person','size'),cal=('run2','sum'),
         early=('early','sum'),early_no_edge=('early_no_edge','sum'),held=('held','sum'),valid_scale=('valid_scale','sum'),
         valid_xy_scale=('valid_xy_scale','sum'),terminal_mean_ties=('terminal_ties','mean'),supervised_mean_ties=('label_ties','mean'),
         directed_mean_ties=('directed_ties','mean')).to_csv(dest/'support.csv')
    a=pd.DataFrame(edge)
    score=[];change=[];forecast=[]
    def record(d,methods,goal,family,**tags):
        q=d.groupby('person')[methods].mean()
        if len(q)<2:return
        for k in methods:
            z=q[k]
            assert z.notna().all()
            score.append(dict(**tags,method=k,n=len(q),units=len(d),mean=z.mean(),sd=z.std(),median=z.median(),low=z.min(),high=z.max()))
            if k=='terminal':continue
            diff=(q.terminal-z) if goal=='increase' else (z-q.terminal)
            change.append(dict(**tags,alternative=k,primary=primary and family and k in ('F','P'),**describe(diff)))
        if tags['metric']=='near_stop':
            change.append(dict(**tags,alternative='chance',primary=primary and family,**describe(q.terminal-50)))
    shown=['terminal','order',*STATES]
    for (t,h,m),b in a.groupby(['task','horizon','metric']):
        for subset,z in [('all',b),('mistakes',b[(b.edge>0)&(b.edge!=b.command)])]:
            record(z,shown+['label','directed'],'increase',False,task=t,metric=m,horizon=h,subset=subset)
    f=pd.DataFrame(future)
    ranks=score_independent(f,stg)
    for (t,h),b in f.groupby(['task','horizon']):
        z=ranks[(ranks.task==t)&(ranks.horizon==h)]
        forecast.append(dict(task=t,horizon=h,active=len(b),available=int(b.available.sum()),later=int(b.later.sum()),
            all_people=b.person.nunique(),eligible_people=z.person.nunique(),pairs=len(z),no_pairs=b.person.nunique()-z.person.nunique()))
        record(z,shown+['speed'],'increase',h==1000,task=t,metric='near_stop',horizon=str(h),subset='cross_stream')
    pd.DataFrame(forecast).to_csv(dest/'forecast.csv',index=False)
    if stg:
        a=pd.DataFrame(trials)
        support=[]
        for subset,q in [('all',a),('complete',a[a.complete]),('timeouts',a[a.edge==0]),('reached',a[a.edge!=0]),('mistakes',a[(a.edge!=0)&(a.command!=a.edge)])]:
            z=q[q.usable]
            support.append(dict(subset=subset,people=z.person.nunique(),trials=len(q),used=len(z),complete=int(q.complete.sum()),none=int((q.valid==0).sum()),
                                steps=int(q.steps.sum()),joint_steps=int(q.valid.sum()),used_steps=int(z.valid.sum())))
            record(z,shown+['zero'],'decrease',subset=='all',task='MI',metric='path_rms',horizon='path',subset=subset)
        pd.DataFrame(support).to_csv(dest/'path.csv',index=False)
    scores=pd.DataFrame(score)
    scores.to_csv(dest/'scores.csv',index=False)
    tests=pd.DataFrame(change)
    if primary:
        assert tests.primary.sum()==5
        tests.loc[tests.primary,'holm']=holm(tests.loc[tests.primary,'p'])
        print(tests[tests.primary][['metric','alternative','n','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
    tests.to_csv(dest/'contrasts.csv',index=False)
    sel=scores[(scores.metric=='near_stop')|((scores.subset=='all')&scores.metric.isin(['path_rms','reached'])&(scores.horizon!='1000'))]
    print(cohort,sel.pivot(index=['task','metric','horizon'],columns='method',values='mean').round(3).to_string())
def run(base,out):
    analyze(base,out/'early',stieger(base,range(1,5)),'V1-4')
    analyze(base,out/'later',stieger(base,range(5,12)),'V5-11')
    analyze(base,out/'Forenzo',forenzo(base,ROOT/'results/S27/source.csv'),'Forenzo')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
