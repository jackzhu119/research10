"""S153/154. Independent session or run replay with immutable earlier inputs."""
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
import sys
import numpy as np
import pandas as pd
from stats_common import describe,holm
from multisite_source import sha
from mi_four import fit
from quota import normalize,apply,winners,outcomes
from pause_transfer import models
from rank_terms import auc
from pre_action import reference
from history_forecast import negative

def read(base):
    block={}
    for r in pd.read_csv(base/'receipts.csv').itertuples():
        f=base/r.file
        if f.stat().st_size!=r.bytes or sha(f)!=r.sha256:raise ValueError
        with np.load(f) as z:
            k=(r.study,r.person,r.day,r.run)
            assert k not in block
            block[k]={s:z[s] for s in z.files}
    return block

def learn(train,k):
    y=np.concatenate([w['y'] for w in train])
    ms={}
    for field in ['task','pre','delay']:
        use=np.concatenate([w['valid'] for w in train]) if field=='delay' else np.ones(len(y),bool)
        a=np.concatenate([w[field] for w in train])[use]
        assert np.isfinite(a).all()
        ms[field]=fit(a,y[use],k)
    return ms

def scores(inputs,ms,bank):
    """No test labels, names, condition order, or clocks as input."""
    z={s:model.predict(inputs[s]) for s,model in ms.items()}
    if bank is not None:
        z['hgd']=np.mean([m.predict(inputs['delay'])[:,[1,0,3,2]] for m in bank],axis=0)
    return z

def filter_scores(z):
    m={};k=z['task'].shape[1];n=len(z['task'])
    for key,s in z.items():
        u=normalize(s);m[key]=u
        if key=='pre':continue
        correct=apply(s,[1]*k);shift=apply(s,[1]*k,offset=1)
        m['past_'+key]=correct['past']
        m['wrong_'+key]=shift['past']
        if key=='task':
            m['prefix']=correct['prefix'];m['shifted']=shift['prefix']
            np.testing.assert_allclose(m['prefix'][::k],u[::k],atol=1.e-12)
        np.testing.assert_allclose(correct['past'][::k],-np.log(k),atol=1.e-12)
        # Deleting all later observations and changing the current score
        # cannot affect an earlier-only forecast.
        for i in [k-2,n-1]:
            v=s[:i+1].copy();v[-1]=1000.
            np.testing.assert_allclose(apply(v,[1]*k)['past'],correct['past'][:i+1],atol=1.e-12)
    return m

def position(block,person,run,day,n):
    """Other participants only. Ties spread uniformly. No template selection."""
    candidates=[w['y'] for (study,p,d,r),w in block.items() if study=='Sun' and p!=person and d==day and r==run]
    # No example for this specific index gives uniform. Jeffreys for proper scores.
    counts=np.full((n,4),.5)
    for y in candidates:counts+=np.eye(4)[y]
    return normalize(np.log(counts)),len(candidates)

def classify(block,p,key,bank):
    if key=='Sun':
        train=[v for (study,i,d,r),v in block.items() if i==p and d==1]
        test=[(r,v) for (study,i,d,r),v in block.items() if i==p and d==2]
        k=4
    else:
        train=[block['Damm-R' if key=='RtoS' else key,p,1,1]];k=5
        test=[(2,block['Damm-S' if key=='RtoS' else key,p,1,2])]
    ms=learn(train,k)
    for run,u in test:
        assert u['valid'].all()
        z=scores({s:u[s] for s in ms},ms,bank)
        m=filter_scores(z)
        n=len(z['task'])
        if key=='Sun':
            for d in [1,2]:
                m['position_session'+str(d)],_=position(block,p,run,d,n)
        yield run,u,z,m,ms

def evaluate(y,m,random):
    k=m['task'].shape[1];n=len(y)
    assert n%k==0
    slot=np.arange(n)%k
    scopes={'all':np.ones(n,bool),'middle':(slot>0)&(slot<k-1),'last':slot==k-1,'first':slot==0}
    for method,logp in m.items():
        v=winners(logp)
        np.testing.assert_allclose(np.exp(logp).sum(1),1.,atol=1.e-12)
        a=outcomes(y,logp)
        b=negative(y,v,k)
        t,ref,_,_=reference(y,v)
        np.testing.assert_allclose(100*t,a['accuracy'])
        for name,i in scopes.items():
            yield dict(method=method,scope=name,n=sum(i),**{field:q[i].mean() for field,q in a.items()},
                shuffle=100*b[i].mean(),expected=100*ref[i].mean() if random else np.nan,
                residual=100*(t-ref)[i].mean() if random else np.nan)

def flags(block,p,u):
    def seen(subset):return any(np.array_equal(u['y'],q['y']) for q in subset)
    return dict(seen_train=seen([v for (k,i,d,r),v in block.items() if d==1 and i!=p]),
           seen_other=seen([v for (k,i,d,r),v in block.items() if d==2 and i!=p]),
           seen_own=seen([v for (k,i,d,r),v in block.items() if d==1 and i==p]))

def summarize(t,dest):
    keys=['study','method','scope'];measures=['accuracy','log_score','brier','expected','residual','shuffle']
    def collapse(x):
        frame=x.groupby(['person']+keys)[measures].mean().reset_index()
        d=frame.groupby(keys)[measures].mean()
        d['people']=frame.groupby(keys).size()
        d['runs']=x.groupby(keys).size()
        d['trials']=x.groupby(keys).n.sum()
        return frame,d
    frame,d=collapse(t)
    d.to_csv(dest/'scores.csv')
    if 'seen_train' in t:
        summaries=[]
        for field in ['seen_train','seen_own','seen_other']:
            for found,g in t.groupby(field):
                _,q=collapse(g)
                summaries.append(q.assign(definition=field,seen=found))
        pd.concat(summaries).to_csv(dest/'strata.csv')
    print(d.reset_index().query("scope=='all' and method in ['task','prefix','past_task','pre','delay','past_delay','shifted','position_session1','position_session2','past_hgd']").round(3).to_string(index=False))
    tests=[]
    for study,g in frame.groupby('study'):
        k=4 if study=='Sun' else 5
        get=lambda m,s,v:g[(g.method==m)&(g.scope==s)].set_index('person')[v]
        checks=[('task','chance','all','accuracy'),('prefix','task','all','accuracy'),
                ('prefix','shifted','all','accuracy'),('past_task','chance','middle','accuracy'),
                ('past_delay','chance','middle','accuracy'),('prefix','task','all','log_score'),
                ('past_task','wrong_task','middle','accuracy'),('past_delay','wrong_delay','middle','accuracy'),
                ('past_task','shuffle','middle','accuracy'),('past_delay','shuffle','middle','accuracy'),
                ('pre','chance','all','accuracy')]
        if study in ['Sun','Damm-R']:
            checks.extend([(m,'zero','middle','residual') for m in ['pre','past_task','past_delay']])
        if study=='Sun':checks+=[('past_hgd','chance','middle','accuracy'),('hgd','chance','all','accuracy')]
        for m,c,scope,field in checks:
            x=get(m,scope,field)
            if c=='chance':x=x-100/k
            elif c=='shuffle':x=x-get(m,scope,'shuffle')
            elif c!='zero':x=x-get(c,scope,field)
            primary=field=='accuracy' and study in ['Sun','Damm-R'] and ((m,c) in [
                ('prefix','task'),('past_task','chance'),('past_delay','chance'),
                ('prefix','shifted') if study=='Sun' else ('task','chance')])
            tests.append(dict(study=study,method=m,against=c,scope=scope,field=field,primary=primary,**describe(x)))
    d=pd.DataFrame(tests);assert sum(d.primary)==4
    d.loc[d.primary,'holm']=holm(d.loc[d.primary,'p'])
    d.to_csv(dest/'effects.csv',index=False)
    print(d[d.primary][['study','method','against','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))

def run(base,key,model,folder,dest):
    b=read(base);bank=models(model) if key=='Sun' else None
    folder.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    rows=[];receipts=[];anatomy=[]
    for study in (['Sun'] if key=='Sun' else ['Damm-R','Damm-S','RtoS']):
        for p in sorted({i for k,i,d,r in b}):
            beta=[];labels=[]
            for run,u,z,m,ms in classify(b,p,study,bank):
                y=u['y']
                tags=flags(b,p,u) if study=='Sun' else {}
                for w in evaluate(y,m,study in ['Sun','Damm-R']):
                    rows.append(dict(study=study,person=p,run=run,**tags,**w))
                f=folder/f'{study}-{p:02}-{run}.npz'
                params={s+'_'+name:getattr(a,name) for s,a in ms.items() for name in ['w','b','r']}
                np.savez_compressed(f,y=y,**m,**params,**{'score_'+s:t for s,t in z.items()})
                receipts.append(dict(file=f.name,study=study,person=p,run=run,sha256=sha(f),bytes=f.stat().st_size))
                labels.extend(y);beta.extend(u['contrast'][:,-1,0])
            if study=='Sun':
                y=np.array(labels);w=-np.array(beta)
                anatomy.append(100*auc(w[y==1],w[y==0]))
    if anatomy:pd.DataFrame([describe(anatomy,null=50)]).to_csv(dest/'anatomy.csv',index=False)
    pd.DataFrame(receipts).to_csv(folder/'receipts.csv',index=False)
    t=pd.DataFrame(rows);t.to_csv(folder/'units.csv',index=False)
    summarize(t,dest)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],*map(Path,sys.argv[3:]))
