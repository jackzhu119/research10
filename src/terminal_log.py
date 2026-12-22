"""S208. Mask factual terminal outcomes, never infer them from a learned cursor."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from paired_feedback_eval import complete_records
from direct_blocks import forenzo
from coarse_time import frontier
from coarse_graph import information

def get(root,ds,p):
    if ds=='Forenzo':
        for b in forenzo(root/'Forenzo-Direct/fer107',p):
            if b.active.dim!=1:continue
            a=b.first()
            yield b.axis,b.task,a.prompt,a.edge,np.array(list(map(len,a.packets))),b.active.cap
    else:
        for a,x,v,L,step,y,edge,cap in complete_records(root,ds,p):
            yield a,'MI',y+1,edge,np.array(list(map(len,x))),cap

def frame(ds,p,run,axis,task,y,e,n,cap):
    if not np.isin(y,[1,2]).all() or not np.isin(e,[-1,0,1,2]).all() or np.any((n<1)|(n>cap)):raise ValueError
    i=np.arange(len(y));paired=i<len(y)//2*2
    valid=paired.copy()
    valid[paired]=np.repeat(y[:sum(paired):2]!=y[1::2],2)
    t=pd.DataFrame(dict(dataset=ds,person=p,run=run,axis=axis,task=task,position=i+1,pair=i//2+1,
         slot=1+i%2,label=y,result=e,ticks=n,cap=cap,paired=paired,valid=valid,correct=e==y,
         unresolved=e<0,other=(e>0)&(e!=y),none=e==0,zero_early=(e==0)&(n<cap),clock=np.where(y==e,n,np.inf)))
    t['series']=ds+'-'+axis+'-'+task
    return t

def subject(job):
    root,ds,p=job
    return pd.concat([frame(ds,p,i,*r) for i,r in enumerate(get(root,ds,p))],ignore_index=True)

def measured(s):
    # Information of complete result code (not times), with equal command priors.
    table=pd.crosstab(s.label,s.result).reindex(index=[1,2],fill_value=0).to_numpy()
    a,b=table
    if not min(a.sum(),b.sum()):raise ValueError('No support')
    p=a/a.sum();q=b/b.sum()
    acc=.5*np.maximum(p,q).sum()
    info=information(list(zip(p,q)))
    x=s.clock[s.label==1].to_numpy();y=s.clock[s.label==2].to_numpy()
    gap=int(s.cap.max())+1
    h=frontier(x,y,gap)
    ba=(np.isfinite(x).mean()+np.isfinite(y).mean())/2
    low=.5+.5*h.value()/h.mass
    np.testing.assert_allclose(low,max(.5,ba),atol=1.e-12)
    if acc+1.e-12<low or info+1.e-12<h.info():raise ArithmeticError('Invalid lower bound')
    return dict(people=s.person.nunique(),attempts=len(s),hits=s.correct.sum(),other=s.other.sum(),
                no_result=s.none.sum(),early_zero=s.zero_early.sum(),cut=s.unresolved.sum(),completion=s.correct.mean(),balanced_hit=ba,
                min_acc=low,result_acc=acc,min_bits=h.info(),result_bits=info)

def held(g):
    # Same single decision, different information: only target-specific time vs all terminal results.
    small=[]
    for p,v in g.groupby('person'):
        train=g[g.person!=p]
        x=train.clock[train.label==1].to_numpy();y=train.clock[train.label==2].to_numpy()
        if not len(x) or not len(y):raise ValueError
        n=train.person.nunique()
        h=frontier(x,y,int(g.cap.max())+1)
        f,t=h.scores(v.clock.to_numpy(),v.clock.to_numpy())
        z=(n*np.where(v.label==1,f,1-t)+.5)/(n+1)
        counts=pd.crosstab(train.label,train.result).reindex(index=[1,2],columns=[-1,0,1,2],fill_value=0).to_numpy()+.5
        probs=counts/counts.sum(1,keepdims=True)
        r=probs[:,v.result.to_numpy(int)+1]
        post=np.where(v.label==1,r[0],r[1])/r.sum(0)
        j=v.copy()
        j['hidden_log']=np.log2(2*z)
        j['full_log']=np.log2(2*post)
        j['hidden_credit']=np.where(j.slot==2,0.,j.hidden_log)
        j['full_credit']=np.where(j.slot==2,0.,j.full_log)
        j['history_accuracy']=np.where(j.slot==2,1.,.5)
        j['history_credit']=0.
        small.append(j)
    return pd.concat(small)

def evaluate(s,old,log,dest):
    cols=['series']
    agg=s.groupby(cols).agg(people=('person','nunique'),attempts=('label','size'),
       complete_positions=('paired','sum'),supported=('valid','sum'),cut=('unresolved','sum'),early_zero=('zero_early','sum'))
    agg['tail']=agg.attempts-agg.complete_positions
    agg['violations']=(agg.complete_positions-agg.supported)//2
    agg.to_csv(dest/'coverage.csv')
    t=s[s.valid].copy()
    all_rows=[];held_rows=[]
    for series,g in s.groupby('series'):all_rows.append(dict(series=series,slot='all',**measured(g)))
    for (series,slot),g in t.groupby(['series','slot']):
        all_rows.append(dict(series=series,slot=str(slot),**measured(g)))
        held_rows.append(held(g))
    a=pd.DataFrame(all_rows);a.to_csv(dest/'rates.csv',index=False)
    test=pd.concat(held_rows)
    keys=['series','slot']
    measures=['hidden_log','full_log','hidden_credit','full_credit','history_accuracy','history_credit']
    # Give the two command labels equal mass within the held series/slot.
    u=test.groupby(keys+['label'])[measures].mean().groupby(keys).mean()
    u.to_csv(dest/'held.csv')
    test.groupby(keys+['person'])[measures].mean().groupby(keys).mean().to_csv(dest/'macro.csv')
    test.to_csv(log/'held.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    x=pd.read_csv(old/'forecasts.csv').query("method=='open'")
    y=test[(test.dataset!='Forenzo')&(test.slot==2)&(test.pair>=2)]
    keys=['axis','person','run','pair']
    v=y.merge(x[keys+['hard','wrong','forced']],on=keys,validate='one_to_one',how='outer',indicator=True)
    assert (v._merge=='both').all() and v.wrong.sum()==0
    v.groupby(['series','person'])[['correct','hard','forced','hidden_credit','history_accuracy','history_credit']].mean().groupby('series').mean().to_csv(dest/'anchor.csv')
    print(agg[['attempts','tail','violations','cut','early_zero']].to_string())
    print(a[a.slot=='all'][['series','completion','min_acc','result_acc','min_bits','result_bits']].round(5).to_string(index=False))
    print(u[['hidden_log','full_log']].round(5).to_string())

def main(root,old,log,dest,workers):
    for f in [log,dest]:f.mkdir(exist_ok=True,parents=True)
    jobs=[(root,ds,p) for ds,n in [('Stieger',62),('Shin',10),('Forenzo',25)] for p in range(1,n+1)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        s=pd.concat(pool.map(subject,jobs),ignore_index=True)
    assert not s.duplicated(['dataset','person','run','position']).any()
    s.to_csv(log/'terminal.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    evaluate(s,old,log,dest)
if __name__=='__main__':main(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
