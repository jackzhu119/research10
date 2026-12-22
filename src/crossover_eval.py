"""S169. Crossover with fixed packets and independent signs. Human labels used for audit only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from digital_partitions import partition,crossover,library
from paired_feedback import native
from fixed_observation import physio
from stats_common import describe,holm

def audit(root,p,task):
    active=[];selected=[];run=[]
    def violations(y):
        return int(np.sum(y[0:2*(len(y)//2):2]==y[1::2]))
    for k in {'MI':(4,8,12),'ME':(3,7,11)}[task]:
        with np.load(root/f'S{p:03}R{k:02}.npz') as v:
            y=v['code'];active.append(y[y>0]);selected.append(y[v['selected']])
            run+=[k]*len(selected[-1])
            assert np.isin(active[-1],[1,2]).all() and np.isin(selected[-1],[1,2]).all()
    z=np.concatenate(selected);t=np.concatenate(active)
    return dict(person=p,task=task,runs=len(active),active=len(t),selected=len(z),
         native_pairs=sum(len(v)//2 for v in active),odd_runs=sum(len(v)%2 for v in active),
         bad_native=sum(violations(v) for v in active),
         bad_retained=sum(violations(v) for v in selected),
         bad_concat=violations(t),bad_selected=violations(z),bad36=violations(z[:36]),
         transitions36=int(np.sum(np.array(run[:36:2])!=np.array(run[1:36:2]))))

def unit(job):
    root,p,task=job
    x=physio(root,p,task)[:36]
    assert x.shape==(36,100) and np.isfinite(x).all()
    records=[]
    for arm,order,n,probe in crossover(p,task):
        packets=[a[:m] for a,m in zip(x,n,strict=True)]
        rows=partition(packets,750,54.6,probe,arm!='crossed')
        records.extend(dict(person=p,task=task,arm=arm,order=order,**r) for r in rows)
    return records,audit(root,p,task)

def summarize(t,a,dest):
    dest.mkdir(exist_ok=True,parents=True)
    cols=['task','person','arm','view']
    curves=t.groupby(cols+['probe'])[['bits','forced','unique','hard','mode','classes','closed_change','open_change']].mean()
    curves.groupby(['task','arm','view','probe']).mean().to_csv(dest/'curves.csv')
    s=curves.xs(18,level='probe')[['bits','forced','unique','classes']].join(
        curves.groupby(cols)[['hard','mode','closed_change','open_change']].mean())
    g=s.groupby(['task','arm','view']).mean()
    g.to_csv(dest/'summary.csv')
    out=[]
    for task,d in s.groupby(level=0):
        z=d.unstack(['arm','view'])
        def diff(k,v):return z[k]['crossed',v]-z[k]['matched',v]
        for key,v in dict(closed_bits=diff('bits','closed'),increment=diff('bits','both')-diff('bits','open'),
                          accuracy=diff('hard','both')).items():
            out.append(dict(task=task,measure=key,**describe(v)))
    e=pd.DataFrame(out);e['holm']=holm(e.p);e['sign_holm']=holm(e.sign_p)
    e.to_csv(dest/'effects.csv',index=False)
    for k in list(a):
        if k.startswith('bad'):a[k[3:].lstrip('_')+'_ok']=(a[k]==0).astype(int)
    g2=a.drop(columns='person').groupby('task').sum()
    g2.to_csv(dest/'clock.csv')
    print(g.round(7).to_string());print(e.round(7).to_string(index=False));print(g2.to_string())

def run(root,log,dest,workers):
    native();library()
    jobs=[(root,p,task) for p in range(1,110) for task in ('MI','ME')]
    with ProcessPoolExecutor(workers) as pool:q,a=zip(*pool.map(unit,jobs),strict=True)
    t=pd.DataFrame(sum(q,[]));a=pd.DataFrame(a)
    log.mkdir(exist_ok=True,parents=True)
    t.to_csv(log/'partitions.csv',index=False);a.to_csv(log/'clock.csv',index=False)
    summarize(t,a,dest)

if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
