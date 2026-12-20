"""S78. Count and test unlabelled laws, including heterogeneous studies and a one-law control."""
from pathlib import Path
from dataclasses import replace
import gc,sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from predictive_order import fit_path,unique_centers,validation,frequency,select
from blind_sparse import views,name,route,forecast
from wide_moments import assemble
from sparse_mixture_eval import order,raw
from wide_data import stg_blocks,template,LABELS,split
from stats_common import describe
from mixed_evaluation import adjusted_rand

CASES=['primary','reverse','uniform','combined']
def groups(base,case):
    tr=[];te=[]
    if case!='uniform':
        parts=raw(base)
        for tag,odd,seed in [(tr,case!='reverse',520001),(te,case=='reverse',520002)]:
            y,blocks=order(parts,odd,seed,False)
            tag.extend(zip(y,blocks,strict=True))
        del parts
    if case in ['uniform','combined']:
        for tag,people,seed in [(tr,split()[0],780011),(te,split()[1],780012)]:
            tag.extend(('Stieger',replace(b,person=100+b.person)) for b in stg_blocks(base,people))
            rng=np.random.default_rng(seed);rng.shuffle(tag)
    assert not {b.person for _,b in tr}&{b.person for _,b in te}
    return tr,te

def stripped(pairs):
    return [replace(b,actual=np.zeros_like(b.command),person=0,visit=0,block=0) for _,b in pairs]

def discover(blocks,threads,cache):
    train=assemble(blocks,2)
    bank=views(train)
    cmd=train.cmd.copy()
    del train
    path=fit_path(bank,threads,cache)
    lib=unique_centers(path)
    # Use run 3 only after every candidate and assignment has been locked.
    val=assemble(blocks,3)
    risk=validation(path,route(val,lib),lib)
    del val
    i=select(risk)
    models={'Selected':path[i],'Single':path[0]}
    naming={k:name(bank,cmd,s.model,s.assignment) for k,s in models.items()}
    return path,risk,i,models,naming

def path_rows(case,path,risk,idx,people):
    f=frequency(risk,people)
    return [dict(case=case,k=s.k,active=len(s.model),iterations=len(s.steps),initial=s.steps[0],
                 fitted=s.cost.mean(),tied_blocks=s.tied,validation=risk[:,i].mean(),
                 selected=i==idx,exact_minimum=risk[:,i].mean()==risk[:,idx].mean(),conditional_frequency=f[i],
                 sizes=' '.join(map(str,np.bincount(s.assignment))),histories=' '.join(m.ref for m in s.model))
            for i,s in enumerate(path)]

def predict(held,models,naming):
    cal=assemble(held,2)
    assign={};ties={};cost={}
    for method,s in models.items():
        q=route(cal,s.model)
        assign[method]=q.argmin(1)
        ties[method]=int(sum((q==q.min(1,keepdims=True)).sum(1)>1))
        cost[method]=q.min(1)
    del cal
    gc.collect()
    test=assemble(held,3)
    out={method:forecast(test,s.model,naming[method],assign[method]) for method,s in models.items()}
    return assign,ties,cost,out

def contingency(y,task,count,levels):
    assert set(y)<=set(levels)
    a=np.zeros((count,len(levels)),int)
    np.add.at(a,(task,np.searchsorted(levels,y)),1)
    return a

def crosswalk(y,assignment,k):
    levels=np.unique(y)
    a=contingency(y,assignment,k,levels)
    i,j=linear_sum_assignment(-a)
    names=np.full(k,'-',object);names[i]=levels[j]
    return levels,names

def rand(a):
    if np.count_nonzero(a)==1:return 1.
    return adjusted_rand(a)

def assessment(tr,te,case,models,naming,predictions):
    # First join of outcomes, task identities and dataset names.
    tasks=np.array([k for k,b in tr]);target=np.array([k for k,b in te])
    people=np.array([b.person for k,b in te])
    actual=np.concatenate([b.actual[b.run==3] for k,b in te])
    cmd=np.concatenate([b.command[b.run==3] for k,b in te])
    ind=np.arange(len(actual))
    hit=actual>0;miss=hit&(actual!=cmd)
    assignment,ties,cost,out=predictions
    identification=[];conf=[];parameters=[];scores=[];effects=[]
    model_accuracy={}
    for key,m in models.items():
        info=dict(case=case,method=key)
        selected=assignment[key]
        levels,legend=crosswalk(tasks,m.assignment,len(m.model))
        for phase,y,g,v,nt in [('train',tasks,m.assignment,m.cost,m.tied),('held',target,selected,cost[key],ties[key])]:
            tab=contingency(y,g,len(m.model),levels)
            identification.append(dict(**info,phase=phase,blocks=len(y),active=len(m.model),nominal=len(levels),
                 tied=nt,correct=sum(legend[g]==y),ari=rand(tab),calibration=v.mean()))
            for h,row in enumerate(tab):
                conf.extend(dict(**info,phase=phase,cluster=h,matched=legend[h],nominal=t,count=n)
                            for t,n in zip(levels,row,strict=True))
        for h,(c,q) in enumerate(zip(m.model,naming[key],strict=True)):
            label=legend[h]
            truth=None if label=='-' else template('MI' if label=='Stieger' else label)
            for j,t in enumerate(q):
                for a,w in enumerate(t.T@c.w):
                    parameters.append(dict(**info,cluster=h,matched=label,ref=c.ref,ties=len(q),orientation=j,
                       axis='xy'[a],source_axis='xy'[abs(t[:,a]).argmax()],signed_match=None if truth is None else np.array_equal(w,truth[a]),
                       **dict(zip(LABELS,w.astype(int)))))
        p,v=out[key]
        prob=np.repeat(people,25);cols=np.repeat(target,25)
        support=p[ind,actual-1]*100
        model_accuracy[key]=support
        for group,mask in [('all',np.ones_like(cmd,bool))]+[(k,cols==k) for k in levels]:
            for name_,ok,s in [('reached',hit,support),('on_error',miss,support),('goal_on_error',miss,100*p[ind,cmd-1]),
                               ('dispersion',np.ones_like(cmd,bool),np.repeat(v,25))]:
                u=mask&ok
                a=pd.Series(s[u]).groupby(prob[u]).mean()
                scores.append(dict(**info,group=group,measure=name_,events=u.sum(),people=len(a),mean=a.mean(),median=a.median(),sd=a.std()))
    for group,mask in [('all',hit)]+[(k,hit&(cols==k)) for k in levels]:
        x=(model_accuracy['Selected']-model_accuracy['Single'])[mask]
        a=pd.Series(x).groupby(prob[mask]).mean()
        effects.append(dict(case=case,group=group,primary=case=='primary' and group=='all',**describe(a)))
    return dict(identification=identification,confusion=conf,weights=parameters,scores=scores,changes=effects)

def experiment(base,case,threads,cache):
    if case not in CASES:raise ValueError('Unknown case')
    tr,te=groups(base,case)
    print(case,'blocks',len(tr),len(te),flush=True)
    path,risk,idx,models,naming=discover(stripped(tr),threads,cache)
    rows=path_rows(case,path,risk,idx,[b.person for k,b in tr])
    gc.collect()
    predicted=predict(stripped(te),models,naming)
    data=assessment(tr,te,case,models,naming,predicted)
    data['order']=rows
    return data

def run(base,dest,threads,cache,scope='all'):
    dest.mkdir(exist_ok=True,parents=True)
    for case in CASES if scope=='all' else [scope]:
        records=experiment(base,case,threads,cache)
        for k,rows in records.items():
            f=pd.DataFrame(rows);target=dest/(k+'.csv')
            if target.exists():
                prev=pd.read_csv(target)
                if (prev.case!=case).any():f=pd.concat([prev[prev.case!=case],f],ignore_index=True)
            f.to_csv(target,index=False)
        print(pd.DataFrame(records['order']).query("selected or k==1").to_string(index=False),flush=True)
        print(pd.DataFrame(records['identification']).to_string(index=False))
        print(pd.DataFrame(records['changes']).query("group=='all'").to_string(index=False),flush=True)
        gc.collect()

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]),*sys.argv[5:])
