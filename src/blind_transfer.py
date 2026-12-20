"""S36. Run-3 held-out loss with no observed outcomes in the operational estimator."""
from pathlib import Path
import sys
from functools import lru_cache
from multiprocessing import Pool
import numpy as np
import pandas as pd
from stats_common import describe,holm
from observer import Observer,ModelBank,Candidate,off_axis
from stream_input import heldout,known,packet,STRICT
from time_forecast import outcomes
BANK=lru_cache(maxsize=1)(ModelBank)
METHODS=['Prompt','PromptEEG','H','Compact','P','Known','Privileged']

def blind(amp,cmd,n,start,bank,fixed=None,models=('Compact',)):
    """The operational forecast has no edge argument. End index is used only after forecast."""
    cal=start+25
    tracker=Observer([packet(amp,cmd,n,i) for i in range(start)],
                     [packet(amp,cmd,n,i) for i in range(start,cal)],bank,fixed=fixed)
    predicted={};edges=tracker.calibration.copy()
    assert len(cmd)-cal==25
    for j in range(cal,len(cmd)):
        res=tracker.forecast(cmd[j],amp[j,STRICT],models)
        if res is not None:predicted[j]=res
        edges.append(tracker.complete(*packet(amp,cmd,n,j)))
    return predicted,np.stack(edges),tracker.selected

def privileged(item,bank):
    tags,amp,cmd,edges,n,start=item
    state=Candidate(*known(tags),[packet(amp,cmd,n,i) for i in range(start)])
    pred={}
    for j in range(start,len(cmd)):
        if j==start+25:state.freeze_initial()
        if j>=start+25:
            row=state.features(cmd[j],amp[j,STRICT],j-start-24)
            if row is not None:
                pred[j]=bank.probabilities('y' if cmd[j]<=2 else 'x','Compact',row)
        y,a=packet(amp,cmd,n,j)
        state._commit(y,edges[j],a@state.mat)
    return pred

def one(item):
    tags,amp,cmd,edges,n,start=item
    inputs=amp,cmd,n,start,BANK()
    pred,replay,chosen=blind(*inputs,models=METHODS[:4])
    p,_,_=blind(*inputs,fixed=(tags['task'],'P'))
    k,_,_=blind(*inputs,fixed=known(tags))
    actual=privileged(item,BANK())
    assert pred.keys()==p.keys()==k.keys()==actual.keys()
    for i,r in pred.items():
        r.update(P=p[i]['Compact'],Known=k[i]['Compact'],Privileged=actual[i])
    assert len(pred)==np.sum((cmd[start+25:-1]<=2)==(cmd[start+26:]<=2))
    out=[dict(**tags,axis='y' if cmd[i]<=2 else 'x',W=off_axis(cmd[i],edges[i]),**r) for i,r in pred.items()]
    checks=[]
    for run in (2,3):
        a=slice((run-2)*25,(run-1)*25)
        true=edges[start:][a];scores=replay[a][np.arange(25),true]
        checks.append(dict(**tags,run=run,ties=int(len(chosen)>1),matched=float(known(tags) in chosen)/len(chosen),
                n=len(true),recovered=scores.sum(),timeouts=sum(true==0),timeout_correct=scores[true==0].sum(),
                reached_correct=scores[true>0].sum(),at_cap_hits=sum((n[start:][a]==151)&(true>0))))
    return out,checks

def summarize(df,quality,dest):
    storage=[]
    targets=df.W.values
    for k in METHODS:
        prob=np.stack(df[k].values)
        out=outcomes(np.log(prob),targets)
        storage.append(pd.DataFrame({k+'_'+name:v for name,v in out.items()}))
    z=pd.concat([df.drop(columns=METHODS),*storage],axis=1)
    totals=[];scores=[];changes=[];quality_rows=[]
    for ds,t in z.groupby('dataset'):
        for task,g in [('all',t)]+([] if ds!='Forenzo' else list(t.groupby('task'))):
            q=quality[quality.dataset==ds]
            if task!='all':q=q[q.task==task]
            for run,u in q.groupby('run'):
                a=u.groupby('person').sum(numeric_only=True)
                r=a.recovered/a.n
                quality_rows.append(dict(dataset=ds,task=task,run=run,people=len(a),blocks=len(u),ties=u.ties.sum(),
                    matched=u.matched.mean(),events=u.n.sum(),timeouts=u.timeouts.sum(),cap_hits=u.at_cap_hits.sum(),
                    recovered=u.recovered.sum(),recovery_pct=100*r.mean(),
                    reached_pct=100*(a.reached_correct/(a.n-a.timeouts)).mean(),
                    timeout_pct=100*(a.timeout_correct/a.timeouts).mean()))
            for axis,f in [('both',g)]+list(g.groupby('axis')):
                key=dict(dataset=ds,task=task,axis=axis)
                totals.append(dict(**key,people=f.person.nunique(),pairs=len(f),negative=sum(f.W<0),zero=sum(f.W==0),positive=sum(f.W>0)))
                per=f.groupby('person').mean(numeric_only=True)
                for metric in ['loss','direction','occurrence','sign_loss','sign_accuracy','accuracy','brier']:
                    d=pd.DataFrame({m:per[m+'_'+metric] for m in METHODS})
                    for name,s in d.items():
                        scores.append(dict(**key,metric=metric,model=name,n=s.count(),mean=s.mean(),sd=s.std(),median=s.median()))
                    if axis!='both' and metric!='loss':continue
                    for prev in METHODS:
                        if prev=='Compact':continue
                        main=axis=='both' and ds!='later' and task=='all' and metric=='loss' and prev in ('Prompt','H','PromptEEG','P')
                        change=(d[prev]-d.Compact).dropna()*(-1 if 'accuracy' in metric else 1)
                        changes.append(dict(**key,metric=metric,base=prev,model='Compact',primary=main,**describe(change)))
    c=pd.DataFrame(changes)
    assert c.primary.sum()==8
    c.loc[c.primary,'holm']=holm(c.loc[c.primary,'p'])
    c.to_csv(dest/'changes.csv',index=False)
    pd.DataFrame(scores).to_csv(dest/'scores.csv',index=False)
    pd.DataFrame(totals).to_csv(dest/'coverage.csv',index=False)
    pd.DataFrame(quality_rows).to_csv(dest/'recovery.csv',index=False)
    print(c[(c.axis=='both')&(c.task=='all')&(c.metric=='loss')][['dataset','base','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))

def run(base,dest,jobs=1):
    dest.mkdir(exist_ok=True,parents=True)
    records=[];checks=[]
    with Pool(jobs) as pool:
        for rows,check in pool.imap(one,heldout(base)):
            records.extend(rows);checks.extend(check)
    summarize(pd.DataFrame(records),pd.DataFrame(checks),dest)

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1)
