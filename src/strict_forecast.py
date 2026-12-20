"""S35. Isolate strict late drive, cumulative frequency, recency and reference changes."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from time_forecast import (off,direction,Sequence,SCHED,HIST,SETS,one_block,four,stg,fer,predict,split,VIEWS,FIRST)
from stats_common import holm,describe

STRICT=VIEWS['D'][:-3]
assert (STRICT[-1]+FIRST)*40==-120 and (STRICT[0]+FIRST)*40-160==-960
NO_LAST=['old_plus','old_minus','old_timeout']
DRIFT=['idle_shift','abs_idle_shift','active_shift','abs_active_shift','idle_scale','active_scale']
IDLE=four('clean')[:2];ACTIVE=four('clean')[2:]
STATE=SETS['H']+DRIFT
MODELS={'S':SCHED,'NoLast':SCHED+NO_LAST,'Rates':SCHED+HIST[:3],'Last':SCHED+HIST[3:],
        'H':SETS['H'],'State':STATE,'Parallel':STATE+ACTIVE,'Perpendicular':STATE+IDLE,
        'Both':STATE+IDLE+ACTIVE,'Compact':SETS['H']+IDLE+ACTIVE,'FullD':SETS['D_only'],
        'Prompt':SCHED[:5],'PromptEEG':SCHED[:5]+IDLE+ACTIVE}
COMPARE=[('NoLast','H'),('State','Both'),('Parallel','Both'),('S','NoLast'),('S','Last'),('Rates','H'),
         ('H','State'),('H','Compact'),('Perpendicular','Both'),('Compact','Both'),('Compact','FullD'),
         ('Prompt','PromptEEG'),('H','PromptEEG'),('PromptEEG','Compact')]

class Strict(Sequence):
    def features(self,pre,y,run,slot):
        if self.first is None:self.frozen=self.ref()
        out=super().features(pre,y,run,slot)
        if out is None:return None
        idle=int(y<=2);active=1-idle
        py,pu,_,_=self.previous
        w=off(py,pu)
        old=self.counts[idle]-np.array([w==1,w==-1,pu==0,1])
        assert old[3]>0 and np.all(old>=0)
        out.update(zip(NO_LAST,old[:3]/old[3]))
        mu,sd=self.ref();m0,s0=self.frozen
        def orient(z):
            a,b=z[idle],z[active]*direction(y)
            return [a,abs(a),b,abs(b)]
        out.update(zip(four('clean'),orient(np.arcsinh((pre[STRICT].mean(0)-mu)/sd))))
        out.update(zip(DRIFT,orient((mu-m0)/s0)+list(np.log(sd/s0)[[idle,active]])))
        return out

def table(stream):
    data=pd.DataFrame([row for item in stream for row in one_block(item,Strict)])
    assert np.isfinite(data[list(set(sum(MODELS.values(),[])))].values).all()
    return data

def inputs(base):
    a,b=split()
    train=table(stg(base,a,range(1,5)))
    val=table(stg(base,b,range(5,12)))
    other=table(fer(base))
    switch={'MIOSA1':'MIOSA2','MIOSA2':'MIOSA1','MI':'OSA'}
    flipped=table(item for item in fer(base,switch) if item[0]['task'] in switch)
    ref=other[other.task.isin(switch)].reset_index(drop=True)
    pd.testing.assert_frame_equal(ref[['person','visit','slot_index','task','W','axis','command',*SETS['H']]],
                                  flipped[['person','visit','slot_index','task','W','axis','command',*SETS['H']]])
    flipped['dataset']='exchanged'
    return train,pd.concat([val,other,flipped],ignore_index=True)

def run(base,dest):
    dest.mkdir(exist_ok=True,parents=True)
    a,b=inputs(base)
    assert len(a)==2907 and len(b[b.dataset=='Stieger'])==10226
    d=predict(a,b,dest,MODELS)
    scores=[];contrasts=[];counts=[]
    full=d[d.dataset!='exchanged']
    metrics=['loss','occurrence','direction','sign_loss','accuracy','sign_accuracy','brier']
    def report(meta,x,y,metric,base,mod,main=False):
        g=(x-y).dropna()*(1 if 'accuracy' not in metric else -1)
        contrasts.append(dict(**meta,metric=metric,base=base,model=mod,primary=main,**describe(g)))
    for ds,f in full.groupby('dataset'):
        arms=[('all',f)]+([] if ds=='Stieger' else list(f.groupby('task')))
        for task,q in arms:
            for axis,t in [('both',q)]+list(q.groupby('axis')):
                key=dict(dataset=ds,task=task,axis=axis)
                counts.append(dict(**key,people=t.person.nunique(),pairs=len(t),other=sum(t.W==0),positive=sum(t.W>0),negative=sum(t.W<0)))
                root=axis=='both' and (ds=='Stieger' or task=='MI')
                z=t.groupby('person').mean(numeric_only=True)
                for metric in metrics:
                    u=pd.DataFrame({k:z[k+'_'+metric] for k in MODELS})
                    for mod in u:
                        v=u[mod].dropna()
                        scores.append(dict(**key,model=mod,metric=metric,n=len(v),mean=v.mean(),sd=v.std(),median=v.median()))
                    if not root and metric!='loss':continue
                    for prev,now in COMPARE:
                        main=root and metric=='loss' and (prev,now) in COMPARE[:3]
                        report(key,u[prev],u[now],metric,prev,now,main)
    for t in ('MI','MIOSA1','MIOSA2','both_roles'):
        taskset=['MIOSA1','MIOSA2'] if t=='both_roles' else [t]
        g=d[d.task.isin(taskset)&d.dataset.isin(['exchanged','Forenzo'])]
        x=g[g.dataset=='Forenzo'].reset_index(drop=True);y=g[g.dataset=='exchanged'].reset_index(drop=True)
        pd.testing.assert_frame_equal(x[['task','person','visit','W','axis']],y[['task','person','visit','W','axis']])
        np.testing.assert_allclose(x['H_loss'],y['H_loss'],rtol=0,atol=1e-10)
        for axis in ['both','x','y']:
            mask=np.ones(len(x),bool) if axis=='both' else x.axis==axis
            left=x[mask].groupby('person').mean(numeric_only=True)
            right=y[mask].groupby('person').mean(numeric_only=True)
            for metric in metrics:
                name='Compact_'+metric
                report(dict(dataset='Forenzo',task=t,axis=axis),right[name],left[name],metric,'Exchange','Compact',
                       main=t in ('MIOSA1','MIOSA2') and metric=='loss' and axis=='both')
    x=pd.DataFrame(contrasts)
    assert x.primary.sum()==8
    x.loc[x.primary,'holm']=holm(x.loc[x.primary,'p'])
    x.to_csv(dest/'changes.csv',index=False)
    pd.DataFrame(scores).to_csv(dest/'scores.csv',index=False)
    pd.DataFrame(counts).to_csv(dest/'coverage.csv',index=False)
    print(x[x.primary][['dataset','task','base','model','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
    y=x[(x.metric=='loss')&(x.axis=='both')&x.task.isin(['all','MI'])]
    print(y.pivot(index=['dataset','task'],columns=['base','model'],values='estimate').round(2).to_string())
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
