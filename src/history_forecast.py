"""S147. Turn evidence of PAST actions into a cue forecast. No current action data."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from quota import infer,normalize,outcomes,winners
from pre_action import reference
from stats_common import describe,holm
from multisite_source import sha

def earlier(pre,k=4,offset=0):
    """pre[t] = likelihood for t-1 available before the action at t."""
    if pre.ndim!=2 or pre.shape[1]!=k or not 0<=offset<min(k,len(pre)):raise ValueError
    result=np.full_like(pre,-np.log(k),dtype=float)
    full,tail=divmod(len(pre)-offset,k)
    end=offset+full*k
    for lo,hi,n in [(offset,end,k),(end,len(pre),tail)]:
        if hi==lo:continue
        z=pre[lo:hi].reshape(-1,n,k)
        evidence=np.zeros_like(z)
        evidence[:,:-1]=z[:,1:]
        result[lo:hi]=infer(evidence,(1,)*k)['past'].reshape(-1,k)
    return result

def negative(y,vote,k=4):
    """Average over every other packet as donor of the whole history."""
    v=vote.reshape(-1,k,k);a=np.eye(k)[y].reshape(-1,k,k)
    if len(a)<2:raise ValueError
    return (a*((v.sum(0)-v)/(len(v)-1))).sum(2).ravel()

def analyze(y,logp):
    actual,ref,prev,lag=reference(y,winners(logp))
    miss=outcomes(y,logp)
    values=dict(accuracy=100*actual,gain=100*actual-25,expected=100*ref,residual=100*(actual-ref),
           lag=100*lag,shuffled=100*negative(y,winners(logp)),log_score=miss['log_score'],brier=miss['brier'])
    return values

def unit(v):
    y=v['y'];s=v['history_scores']
    methods={'prior':earlier(s),'unary':normalize(v['pre']),'shifted':earlier(s,offset=1)}
    # Verify exact causal invariance and non-use of first features.
    copy=s.copy();copy[::4]=np.array([1234.,-100.,16.,800.])
    np.testing.assert_array_equal(earlier(copy),methods['prior'])
    for i in range(4):
        for j in [i,len(y)-4+i]:
            np.testing.assert_array_equal(earlier(s[:j+1]),methods['prior'][:j+1])
    values={k:analyze(y,t) for k,t in methods.items()}
    return methods,values

def summarize(frame,dest):
    who=['dataset','method','scope'];t=frame.groupby(who+['person']).mean(numeric_only=True).reset_index()
    g=t.groupby(who)
    table=g.mean(numeric_only=True).drop(columns=['person','day'])
    table['events']=frame.groupby(who).events.sum();table['people']=g.person.size()
    table.to_csv(dest/'scores.csv')
    print(table.xs('prior',level='method')[['accuracy','expected','residual','shuffled','log_score']].round(3).to_string())
    rows=[]
    for (ds,scope),q in t.groupby(['dataset','scope']):
        a=q.pivot(index='person',columns='method',values='accuracy')
        v=q[q.method=='prior'].set_index('person');u=q[q.method=='unary'].set_index('person')
        for name,values in [('chance',a.prior-25),('unary',a.prior-a.unary),('shifted',a.prior-a['shifted']),
                            ('shuffled',v.accuracy-v.shuffled),('residual',v.residual),('unary_residual',u.residual),
                            ('unary_chance',a.unary-25),('unary_expected',u.expected-25)]:
            if values.abs().max()<1.e-10:values=values*0
            primary=(scope=='middle' and name in ('unary','chance')) or (scope=='all' and name=='shifted')
            rows.append(dict(dataset=ds,scope=scope,contrast=name,primary=primary,**describe(values)))
    z=pd.DataFrame(rows);sel=z.primary;assert sel.sum()==6
    z.loc[sel,'holm']=holm(z[sel].p)
    z.to_csv(dest/'effects.csv',index=False)
    print(z[sel|((z.scope=='middle')&(z.contrast=='unary_residual'))][['dataset','scope','contrast','estimate','lo','hi','positive','negative','holm','sign_p']].round(5).to_string(index=False))

def run(source,folder,dest):
    dest.mkdir(exist_ok=True,parents=True);folder.mkdir(exist_ok=True,parents=True)
    rec=[];rows=[]
    for row in pd.read_csv(source/'receipts.csv').itertuples():
        f=source/row.file
        if sha(f)!=row.sha256 or f.stat().st_size!=row.bytes:raise ValueError
        with np.load(f) as v:
            h,values=unit(v);y=v['y']
        keys=dict(dataset=row.dataset,person=row.person,day=row.day)
        g=folder/f.name
        np.savez_compressed(g,y=y,**h)
        rec.append(dict(**keys,file=g.name,bytes=g.stat().st_size,sha256=sha(g)))
        j=np.arange(len(y))%4+1
        for who,d in values.items():
            for scope,ix in [('middle',(j==2)|(j==3)),('all',j>0),('later',j>1)]+[(str(i),j==i) for i in range(1,5)]:
                rows.append(dict(**keys,scope=scope,method=who,events=ix.sum(),**{k:v[ix].mean() for k,v in d.items()}))
    pd.DataFrame(rec).to_csv(folder/'receipts.csv',index=False)
    summarize(pd.DataFrame(rows),dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
