"""S42. Predict physical output edges for unseen users without a projection dictionary."""
from pathlib import Path
import sys
from multiprocessing import Pool
from collections import defaultdict
import numpy as np
import pandas as pd
from inverse_projection import solve,orient,agree,cosines,unit,score,project
from inverse_data import Sufficient,conventional,process,sources
from terminal_order import MODELS
from controller import MAPS
from stats_common import describe,holm

def datasets(base,pool):
    parts=defaultdict(list)
    for tag,d in pool.imap(process,enumerate(sources(base))):parts[tag].append(d)
    for tag,items in sorted(parts.items()):
        yield tag,Sufficient.concatenate(items)

def solve_one(job):
    name,design,seed=job
    best,runs=solve(design,seed)
    return name,best,dict(starts=len(runs),converged=sum(a['success'] for a in runs),
           median_cost=np.median([a['cost'] for a in runs]),worst_cost=max(a['cost'] for a in runs))

def design_label(name,truth):
    return (truth if name=='Mean' else name), name=='Mean'

def plans(data):
    t=0
    for tag,d in data:
        src,tgt=conventional(tag,d.person)
        for direction in (('primary','reverse') if tag[0]=='Forenzo' else ('primary',)):
            if direction=='reverse':src,tgt=tgt,src
            assert not set(src)&set(tgt)
            train=d.subset((d.run==2)&np.isin(d.person,src))
            test=d.subset((d.run==3)&np.isin(d.person,tgt))
            assert len(train.n)==len(np.unique(train.block))*25
            assert len(test.n)==len(np.unique(test.block))*25
            assert not set(train.block)&set(test.block)
            key=dict(dataset=tag[0],task=tag[1],split=direction)
            ref='H' if tag[0]=='Stieger' else 'own'
            yield key,train,test,ref,420000+t
            t+=1

def orientation(train,mode,w):
    geom=train.design(mode)
    return orient(project(geom,w),train.cmd,geom.early)

def model_check(key,train,test,ref,answers):
    primary=key['split']=='primary'
    chosen=min(MODELS,key=lambda k:answers[k][0]['cost'])
    models={}
    for name,rec in answers.items():
        ref_id,meanonly=design_label(name,ref)
        w=rec[0]['w']
        trans,vote=orientation(train,ref_id,w)
        models[name]=(ref_id,w,trans,vote)
    # Known weights appear only after all optimizations and orientation choices.
    prior=np.array(MAPS['sum' if key['task']=='MIOSA' else key['task']],float)
    literal=np.array(MAPS[key['task']],float)
    details=[];weights=[];scores=[];changes=[]
    for name,(mode,w,trans,vote) in models.items():
        fit,diag=answers[name]
        cal=train.design(mode);held=test.design(mode)
        cos=cosines(w,prior)
        oriented=np.stack([np.sum((t.T@w)*unit(prior),axis=1) for t in trans])
        details.append(dict(**key,fit=name,selected=name==chosen,reference=mode,n_train=len(set(train.person)),n_test=len(set(test.person)),
             train_events=len(train.n),train_early=cal.early.sum(),test_events=len(test.n),
             objective=fit['cost'],terminal_train=score(cal,w),terminal_test=score(held,w),
             cosine_worse=cos.min(),cosine_mean=cos.mean(),signed_cos_x=oriented[:,0].mean(),signed_cos_y=oriented[:,1].mean(),
             literal_cosine=cosines(w,literal).mean(),request_votes=int(vote.max()),orientation_ties=len(trans),
             winner=fit['start'],success=fit['success'],gradient=fit['max_gradient'],iterations=fit['steps'],**diag))
        for j,t in enumerate(trans):
            for k,vec in enumerate(t.T@w):
                weights.append(dict(**key,fit=name,selected=name==chosen,orientation=j,axis='xy'[k],source_axis='xy'[abs(t[:,k]).argmax()],
                    **dict(zip(['C3','C4','P3','P4','PZ','POZ'],vec))))
    models['Selected']=models[chosen]
    models['KnownRef']=models[ref]
    models['Known']=(ref,unit(prior),[np.eye(2)],None)
    models['Literal']=(ref,unit(literal),[np.eye(2)],None)
    observed=test.actual
    reached=observed>0
    wrong=reached&(observed!=test.cmd)
    predicted={}
    for k,(mode,w,trans,_) in models.items():
        values=project(test.design(mode),w)
        predicted[k]=dict(edge=agree(values,observed,trans),goal=agree(values,test.cmd,trans))
    for metric,mask,label in [('reached',reached,'edge'),('miss',wrong,'edge'),('hit',reached&~wrong,'edge'),
                               ('goal_on_miss',wrong,'goal'),('goal_all',np.ones(len(reached),bool),'goal')]:
        people=test.person[mask]
        g=pd.DataFrame({k:s[label][mask]*100 for k,s in predicted.items()}).groupby(people).mean()
        for k,x in g.items():
            scores.append(dict(**key,metric=metric,model=k,n=len(x),events=len(people),mean=x.mean(),sd=x.std(),minimum=x.min(),median=x.median()))
            if k not in ('KnownRef','Known','Literal','Mean') or metric not in ('reached','miss'):continue
            delta=g.Selected-x
            result=describe(delta)
            if np.ptp(delta)==0:result['p']=1. if delta.iloc[0]==0 else np.nan
            changes.append(dict(**key,metric=metric,base=k,model='Selected',
                                primary=primary and metric=='reached' and k=='Mean',**result))
    return details,weights,scores,changes

def run(base,dest,jobs):
    dest.mkdir(exist_ok=True,parents=True)
    results=[[],[],[],[]]
    with Pool(jobs) as pool:
        for key,train,test,ref,seed in plans(datasets(base,pool)):
            iterator=((name,train.design(*design_label(name,ref)),seed) for name in [*MODELS,'Mean'])
            answers={name:(a,b) for name,a,b in pool.imap(solve_one,iterator)}
            for table,items in zip(results,model_check(key,train,test,ref,answers),strict=True):table.extend(items)
    fits,w,s,c=map(pd.DataFrame,results)
    assert c.primary.sum()==6
    c.loc[c.primary,'holm']=holm(c.loc[c.primary,'p'])
    for name,d in [('fits',fits),('weights',w),('scores',s),('changes',c)]:
        d.to_csv(dest/(name+'.csv'),index=False)
    print(fits[fits.selected][['dataset','task','split','fit','cosine_mean','signed_cos_x','signed_cos_y','orientation_ties']].round(5).to_string(index=False))
    print(s[(s.metric=='reached')&s.model.isin(['Known','KnownRef','Selected','Literal','Mean'])].pivot(index=['dataset','task','split'],columns='model',values='mean').round(2).to_string())

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1)
