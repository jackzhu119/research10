"""S76. What does the history discontinuity add to a chronological three-way forecast?"""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from repr_blocks import READERS,jobs
from memory_boundary import law,boundary
from clock_exit import models
from null_projection import split
from softmax import Logistic,metrics
from stats_common import describe,holm

BASE=['horizontal','right_up','slot','prev','prev_length']
EXTRA={
    'control':[], 'jump':['jump'], 'adjacent':['adjacent'], 'history':['history'],
    'pilot':['pilot','abs_pilot'], 'exact':['exact','abs_exact'],
    'pilot_jump':['pilot','abs_pilot','jump'],
    'pilot_history':['pilot','abs_pilot','history'],
    'exact_jump':['exact','abs_exact','jump']}
COMPARISONS=[('jump','control'),('exact','pilot'),('jump','adjacent'),('history','control'),
             ('exact','control'),('pilot','control'),('pilot_jump','pilot'),('pilot_history','pilot'),
             ('exact_jump','exact'),('pilot_history','exact')]

def variables(a,pre,rule,run,horizontal):
    if a.dim!=1 or a.missing:raise ValueError('Needs full one-dimensional traces')
    ix,stats=models(a,{'m':rule},run)
    mean,second=stats['m'][:,0].T
    sd=np.sqrt(second-mean**2)
    warm=np.concatenate([x for j,x in zip(a.run,a.x,strict=True) if j==1])
    m0=warm.mean();s0=warm.std()
    z,count=boundary(a,rule)
    sign=3-2*a.command[ix]
    prev=np.r_[0,3-2*a.command[ix[:-1]]]
    current=pre[ix,2,0]
    pilot=np.arcsinh((current-m0)/s0)
    exact=np.arcsinh((current-mean)/sd)
    t=pd.DataFrame(dict(horizontal=horizontal,right_up=sign,slot=np.arange(len(ix))+1,prev=sign*prev,
                  prev_length=np.r_[0,a.n[ix[:-1]]]/a.cap,jump=sign*z[ix,0,0,0],adjacent=sign*z[ix,0,0,2],
                  history=sign*(m0-mean)/s0,pilot=sign*pilot,abs_pilot=abs(pilot),
                  exact=sign*exact,abs_exact=abs(exact),sources=count[ix,0,0]))
    assert np.array_equal(t.jump.notna(),t.sources.gt(0))
    assert np.isfinite(t.loc[t.sources>0].values).all()
    return ix,t

def frame(b,run):
    rep,rule=law(b)
    a=b.project(rep,training=run==2)
    ix,t=variables(a,b.early(rep)[:len(a.n)],rule,run,int(b.axis=='LR'))
    edge=b.actual[ix];assert (edge>=0).all()
    t['label']=np.where(edge==0,0,np.where(edge==b.command[ix],1,2))
    return t.assign(person=b.person,dataset=b.dataset,task=b.task,run=run,visit=b.visit)

def collect(job):
    base,ds,p,train=job
    rows=[frame(b,2 if train else 3) for b in READERS[ds](base,p) if b.dim==1 and
          (ds!='Stieger' or (b.visit<=4)==train)]
    return pd.concat(rows,ignore_index=True)

def evaluate(train,test):
    records=[];coeff=[]
    w=1/train.groupby('person').person.transform('size').values
    for key,cols in EXTRA.items():
        cols=BASE+cols
        fit=Logistic().fit(train[cols].values,train.label.values,w)
        assert np.array_equal(fit.classes,[0,1,2])
        for i,var in enumerate(['intercept']+cols):
            coeff.append(dict(model=key,variable=var,center=fit.mean[i-1] if i else 0,
                    scale=fit.scale[i-1] if i else 1,timeout=fit.B[i,0],hit=fit.B[i,1],opposite=fit.B[i,2]))
        scores=metrics(fit.logprob(test[cols].values),test.label.values)
        for col in ['loss','brier']:scores[col]*=1000
        records.append(test[['dataset','person','task']].assign(model=key,**scores))
    return pd.concat(records,ignore_index=True),pd.DataFrame(coeff)

def summarize(d):
    out=[];avg=[]
    for ds,t in d.groupby('dataset'):
        for tag,g in [('all',t)]+(list(t.groupby('task')) if ds=='Forenzo' else []):
            for metric in ['loss','brier','accuracy']:
                r=g.groupby(['person','model'])[metric].mean().unstack()
                info=dict(dataset=ds,task=tag,measure=metric)
                for k in EXTRA:avg.append(dict(**info,model=k,people=len(r),mean=r[k].mean(),median=r[k].median()))
                for new,base in COMPARISONS:
                    val=(r[base]-r[new])*(-1 if metric=='accuracy' else 1)
                    primary=tag=='all' and metric=='loss' and (new,base) in COMPARISONS[:2]
                    out.append(dict(**info,model=new,comparator=base,primary=primary,**describe(val)))
    o=pd.DataFrame(out);assert o.primary.sum()==6
    o.loc[o.primary,'holm']=holm(o.loc[o.primary,'p'])
    return o,pd.DataFrame(avg)

def run(base,dest,n):
    train,test=split()
    inputs=[(*j,j[1]=='Stieger' and j[2] in train) for j in jobs(base) if j[1]!='Wang']
    with ProcessPoolExecutor(max_workers=n) as pool:r=pd.concat(pool.map(collect,inputs),ignore_index=True)
    cov=r.groupby(['dataset','run','task']).agg(people=('person','nunique'),total=('person','size'),eligible=('jump','count')).reset_index()
    good=r[r.sources>0];tr=good[good.run==2];te=good[good.run==3]
    assert set(tr.dataset)=={'Stieger'} and set(tr.person)==set(train)
    assert set(te[te.dataset=='Stieger'].person)==set(test)
    score,coef=evaluate(tr,te);effects,means=summarize(score)
    dest.mkdir(exist_ok=True,parents=True)
    for name,t in [('coverage',cov),('coefficients',coef),('changes',effects),('metrics',means)]:
        t.to_csv(dest/(name+'.csv'),index=False)
    print(cov.to_string(index=False))
    print(effects.query("measure=='loss' and task=='all'")[['dataset','model','comparator','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
