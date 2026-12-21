"""S155. Match S144/145/153/154, perturbation checks and proper scores."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from pre_action import partition
from order_generalize import read
from stats_common import describe,holm
from multisite_source import sha
from translation import train,alternatives,exact,center_prefix
from quota import outcomes,normalize,apply

def sources(base):
    for key,p,d,v,tr,te,_,original,*_ in partition(base):
        yield key,p,d,v['task'][tr],v['y'][tr],[(1,v['task'][te],v['y'][te],original)]
    for flag,tag in [('Sun','Sun153'),('Damm','Damm154')]:
        root=base/'new'/tag
        rec=pd.read_csv(root/'receipts.csv')
        key='Sun' if flag=='Sun' else 'Damm-R'
        block=read(base/'new'/(flag+'Inputs'))
        for p,r in rec[rec.study==key].groupby('person'):
            training=[v for (s,i,d,h),v in block.items() if i==p and s==key and (d==1 if flag=='Sun' else h==1)]
            test=[]
            for w in r.itertuples():
                f=root/w.file
                assert sha(f)==w.sha256
                v=block[key,p,2 if flag=='Sun' else 1,w.run]
                with np.load(f) as q:
                    np.testing.assert_array_equal(q['y'],v['y'])
                    test.append((w.run,v['task'],v['y'],q['score_task']))
            yield key,p,1,np.concatenate([a['task'] for a in training]),np.concatenate([a['y'] for a in training]),test

def stress(r,g,a,y):
    k=r.shape[1];n=len(r)
    protected=exact(a*r,a*g)['prefix']
    for event,start in [('constant',0),('step',(n//(2*k))*k)]:
        agg={}
        for j in range(k):
            z=r.copy();z[start:]+=g[j]
            # Use one whole training template as a fixed translation,
            # averaging effects over all class directions. No fitted amplitude.
            unary=z-.5*np.diag(g)
            pre=apply(a*unary,[1]*k)['prefix']
            mean,combined=center_prefix(a*z,a*g,'previous')
            e=exact(a*z,a*g)['prefix']
            if not start:np.testing.assert_allclose(e,protected,rtol=1.e-9,atol=1.e-9)
            for method,lp in dict(cal=normalize(a*unary),cal_prefix=pre,previous=mean,
                          previous_prefix=combined,exact=e).items():
                scores=outcomes(y[start:],lp[start:])
                for metric,w in scores.items():agg.setdefault((method,metric),[]).append(w.mean())
        for key in ['cal','cal_prefix','previous','previous_prefix','exact']:
            yield dict(event=event,method=key,n=n-start,**{m:np.mean(q) for (name,m),q in agg.items() if name==key})

def one(args):
    folder,(study,p,d,c,y,tests)=args
    k=len(np.unique(y));base=dict(study=study,person=p,day=d)
    model=train(c,y,k)
    f=folder/f'{study}-{p:02}-{d}.npz'
    z=dict(**vars(model.model),center=model.center,G=model.G,scale=model.a,held=model.held,fold=model.fold,labels=y)
    rows=[];out=[];signals=[]
    for j,v,target,original in tests:
        assert len(target)%k==0
        np.testing.assert_array_equal(np.sort(target.reshape(-1,k),axis=1),np.tile(np.arange(k),(len(target)//k,1)))
        r=model.predict(v)
        np.testing.assert_allclose(model.model.predict(v),original,atol=1.e-9,rtol=1.e-9)
        q=alternatives(r,model.G,model.a)
        val=dict(score=r,y=target,**q)
        z.update({'run'+str(j)+'_'+name:t for name,t in val.items()})
        for name,lp in q.items():
            u=outcomes(target,lp);slot=np.arange(len(lp))%k
            for scope,idx in [('all',slot>=0),('first',slot==0),('middle',(slot>0)&(slot<k-1)),('last',slot==k-1),('cold',np.arange(len(lp))<k),('warm',np.arange(len(lp))>=k)]:
                rows.append(dict(**base,run=j,scope=scope,method=name,n=idx.sum(),
                           **{h:w[idx].mean() for h,w in u.items()}))
        out.extend([dict(**base,run=j,**b) for b in stress(r,model.G,model.a,target)])
        signals.append(np.std(r.mean(0)))
    np.savez_compressed(f,**z)
    with np.load(f) as q:
        for h,w in z.items():np.testing.assert_array_equal(q[h],w)
    rec=dict(**base,scale=model.a,classes=k,logit_shift=np.mean(signals),file=f.name,bytes=f.stat().st_size,
            sha256=sha(f),training=len(y),test=sum(len(t[2]) for t in tests))
    return rows,out,rec

def means(t,scope):
    m=['accuracy','log_score','brier'];k=['study']+scope+['method']
    # Equal run lengths within each participant and evaluation stratum.
    g=t.groupby(k+['person']);assert g.n.nunique().max()==1
    u=g[m].mean().reset_index()
    a=u.groupby(k)[m].mean()
    a['people']=u.groupby(k).size()
    a['n']=t.groupby(k).n.sum()
    return u,a

def summarize(folder,dest):
    dest.mkdir(exist_ok=True,parents=True)
    t=pd.read_csv(folder/'individual.csv');s=pd.read_csv(folder/'stress.csv')
    u,a=means(t,['scope']);a.to_csv(dest/'scores.csv')
    _,h=means(s,['event']);h.to_csv(dest/'stress.csv')
    m=pd.read_csv(folder/'receipts.csv')
    m.groupby('study').agg(people=('person','nunique'),fits=('file','size'),training=('training','sum'),
            test=('test','sum'),min_slope=('scale','min'),max_slope=('scale','max'),median_slope=('scale','median'),
            mean_slope=('scale','mean'),mean_logit_shift=('logit_shift','mean')).to_csv(dest/'calibration.csv')
    primary=[('exact','previous','accuracy'),('exact','previous_prefix','accuracy'),
            ('exact','cal_prefix','log_score'),('exact','wrong','accuracy')]
    secondary=[('cal','raw','log_score'),('cal_prefix','raw_prefix','log_score'),('cal_prefix','cal','accuracy'),
        ('exact','cal_prefix','accuracy'),('exact','previous_prefix','log_score'),('exact','complete_prefix','accuracy'),
        ('previous','cal','accuracy'),('previous_prefix','previous','accuracy'),('exact','uniform','log_score'),
        ('exact','single_group','accuracy'),('exact','inclusive_prefix','accuracy')]
    rows=[]
    for study,b in u[u.scope=='all'].groupby('study'):
        b=b.set_index(['method','person'])
        k=5 if study=='Damm-R' else 4
        for left,right,metric in primary+secondary:
            x=b.loc[left][metric]
            y=-np.log(k) if right=='uniform' else b.loc[right][metric]
            rows.append(dict(study=study,left=left,right=right,metric=metric,
                primary=study!='Damm-R' and (left,right,metric) in primary,**describe(x-y)))
    d=pd.DataFrame(rows);assert sum(d.primary)==12
    d.loc[d.primary,'holm']=holm(d.loc[d.primary,'p'])
    d.to_csv(dest/'effects.csv',index=False)
    print(a.xs('all',level='scope').accuracy.unstack(0).round(3).to_string())
    print(a.xs('all',level='scope').log_score.unstack(0).round(3).to_string())
    print(d[d.primary][['study','right','metric','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
def run(base,folder,dest):
    folder.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(3) as ex:items=list(ex.map(one,[(folder,b) for b in sources(base)]))
    for name,rows in [('individual',[r for a,b,c in items for r in a]),('stress',[r for a,b,c in items for r in b]),
          ('receipts',[c for a,b,c in items])]:
        pd.DataFrame(rows).to_csv(folder/(name+'.csv'),index=False)
    summarize(folder,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
