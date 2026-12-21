"""S144. Locked splits. Every estimated parameter comes from the calibration rows."""
from pathlib import Path
from dataclasses import asdict
import sys
import numpy as np
import pandas as pd
from stats_common import describe,holm
from multisite_source import sha
from mi_four import fit
from quota import infer,compare,outcomes,winners

def loads(base):
    rows=pd.read_csv(base/'receipts.csv')
    assert rows.person.is_unique
    for r in rows.itertuples():
        f=base/r.file
        if sha(f)!=r.sha256 or f.stat().st_size!=r.bytes:raise ValueError
        with np.load(f,allow_pickle=False) as z:yield r.person,{k:z[k] for k in z.files}

def splits(day,phase,index):
    for d in [1,2]:
        c=(day==d)&(phase=='calibration');f=(day==d)&(phase=='feedback')
        assert c.sum()==240 and f.sum()==160
        yield 'same',d,'task',c,f
        yield 'pre',d,'pre',c,f
        yield 'calibration',d,'task',c&(index<120),c&(index>=120)
        if d==2:yield 'next',d,'task',(day==1)&(phase=='calibration'),f

def forecast(train,labels,test,k=4):
    model=fit(train,labels,k)
    s=model.predict(test)
    np.testing.assert_allclose(model.predict(test[:3]),s[:3],atol=1.e-10,rtol=1.e-10)
    out,hard=compare(s,[1]*k)
    # Independent formula: posterior current-class exclusion by summing permutations.
    from itertools import permutations
    from scipy.special import logsumexp
    perms=np.array(list(permutations(range(k))))
    x=s.reshape(-1,k,k);partial=np.zeros((len(x),len(perms)))
    for i in range(k):
        partial+=x[:,i,perms[:,i]]
        cols=np.stack([logsumexp(partial[:,perms[:,i]==j],axis=1) for j in range(k)],axis=1)
        cols-=logsumexp(cols,axis=1,keepdims=True)
        np.testing.assert_allclose(cols,out['prefix'][i::k],atol=1.e-10,rtol=1.e-10)
    np.testing.assert_allclose(out['offline'][k-1::k],out['prefix'][k-1::k],atol=1.e-10,rtol=1.e-10)
    return dict(logits=s,**asdict(model),**out,greedy=hard)

def records(person,day,split,y,forecast):
    k=forecast['logits'].shape[1]
    part=np.arange(len(y))%k+1
    rows=[];support=[]
    for method in ('unary','prefix','shifted','past','offline','greedy'):
        logp=forecast[method] if method!='greedy' else None
        z=outcomes(y,logp,forecast[method])
        voted=winners(logp) if logp is not None else forecast[method]
        same=winners(forecast['unary'])
        changed=np.abs(voted-same).sum(1)*.5
        for scope in ['all']+list(range(1,k+1)):
            use=np.ones(len(y),bool) if scope=='all' else part==scope
            rows.append(dict(person=person,day=day,split=split,method=method,scope=str(scope),n=sum(use),
                       changed=changed[use].sum(),**{m:v[use].mean() for m,v in z.items()}))
        for j in range(k):
            use=y==j
            support.append(dict(person=person,day=day,split=split,method=method,truth=j+1,n=use.sum(),
                **{'to_'+str(k+1):v for k,v in enumerate(voted[use].sum(0))}))
    return rows,support

def summarize(table,conf,dest,primary='same'):
    k=['split','scope','method']
    s=table.groupby(k+['person']).mean(numeric_only=True).reset_index()
    g=s.groupby(k)
    r=g[['accuracy','log_score','brier']].mean()
    r['n']=g.person.size();r['events']=table.groupby(k).n.sum();r['changed']=table.groupby(k).changed.sum()
    r.to_csv(dest/'scores.csv')
    f=conf.groupby(['split','method','truth']).sum(numeric_only=True).drop(columns=['person','day'])
    f.to_csv(dest/'confusion.csv')
    effects=[]
    for (split,scope),q in s.groupby(k[:2]):
        for metric in ['accuracy','log_score','brier']:
            a=q.pivot(index='person',columns='method',values=metric)
            for ref in ['unary','past','shifted','greedy','offline']:
                if ref=='greedy' and metric!='accuracy':continue
                key=split==primary and scope=='all' and ((metric=='accuracy' and ref in ('unary','past','shifted')) or (metric=='log_score' and ref=='unary'))
                values=a.prefix-a[ref]
                if np.abs(values).max()<1.e-12:values=0*values
                effects.append(dict(split=split,scope=scope,metric=metric,baseline=ref,primary=key,**describe(values)))
    e=pd.DataFrame(effects)
    sel=e.primary
    if primary:
        assert sel.sum()==4
        e.loc[sel,'holm']=holm(e[sel].p)
        print(e[sel][['metric','baseline','n','estimate','lo','hi','positive','negative','holm']].round(6).to_string(index=False))
    e.to_csv(dest/'effects.csv',index=False)
    print(r.accuracy.unstack().round(2).to_string())
    print(r.xs('all',level='scope')[['log_score','brier']].unstack().round(4).to_string())

def run(base,folder,dest):
    dest.mkdir(parents=True,exist_ok=True);folder.mkdir(parents=True,exist_ok=True)
    samples=[];conf=[];rec=[]
    for p,v in loads(base):
        for split,d,task,train,test in splits(v['day'],v['phase'],v['index']):
            assert not (train&test).any() and train.nonzero()[0].max()<test.nonzero()[0].min()
            x=v[task]
            f=forecast(x[train],v['y'][train],x[test])
            path=folder/f'{split}-{d}-{p:03}.npz'
            np.savez_compressed(path,**f,y=v['y'][test],train=np.flatnonzero(train),test=np.flatnonzero(test))
            rec.append(dict(person=p,split=split,day=d,file=path.name,sha256=sha(path),bytes=path.stat().st_size))
            a,b=records(p,d,split,v['y'][test],f);samples+=a;conf+=b
    pd.DataFrame(rec).to_csv(folder/'receipts.csv',index=False)
    summarize(pd.DataFrame(samples),pd.DataFrame(conf),dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
