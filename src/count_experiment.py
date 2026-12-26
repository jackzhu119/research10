"""S289 enumeration, participant-level observed summaries and law diagnostics."""
from pathlib import Path
import pandas as pd
import numpy as np
import sys
from count_graph import graph_law,analytic,row_pmf,posterior
from oddball_design import PERM,CORE,VIS,view,marks,nominal,ROOT
from stats_common import holm

def observables(x):
    # With the designated target relabelled as zero. Four exchangeable distractors.
    counts=np.stack([(x==i).sum(-1)for i in range(1,5)],-1)
    return np.stack(((counts==8).sum(-1).mean(-1),((counts-8)**2).sum(-1).mean(-1),
           (x[:,:,0]==0).mean(-1), (x[:,:,-1]==0).mean(-1),
           ((x[:,:,:-1]==0)&(x[:,:,1:]==0)).sum(2).mean(1),
           ((x[:,:,:-1]!=0)&(x[:,:,:-1]==x[:,:,1:])).sum(2).mean(1),
           (x==0).reshape(len(x),-1,4,10).sum(-1).var((1,2))),1)

def diagnose(x):
    # Equal-tail rank diagnostics conditional on fixed target count and
    # randomized slots, plus i.i.d. distractor labels. No EEG used.
    n=len(x);obs=observables(x[None])[0]
    rng=np.random.default_rng(289);sim=[]
    for _ in range(200):
        a=rng.integers(1,5,size=(100,n,40),dtype='i1')
        keys=np.argpartition(rng.random(a.shape),7,axis=2)[:,:,:8]
        np.put_along_axis(a,keys,0,axis=2)
        sim.append(observables(a))
    z=np.vstack(sim)
    v=2*(1+np.minimum((z<=obs).sum(0),(z>=obs).sum(0)))/(1+len(z))
    v=np.minimum(v,1.)
    return pd.DataFrame(dict(measure=['other_equal_8','distractor_spread','first','last',
                'target_adjacent','other_adjacent','quarter_variance'],observed=obs,
             mean=z.mean(0),p025=np.percentile(z,2.5,axis=0),p975=np.percentile(z,97.5,axis=0),
             p=v,holm=holm(v),replicates=len(z)))

def records(base,k):
    for scope,path,table in view(base,k):
        d,v=marks(table,k);ix=nominal(k,len(v))
        if ix is None:continue
        labels=v[ix]//10-1
        assert np.all(labels==labels[:,:1])and np.array_equal(np.sort(labels[:,0]),np.arange(5))
        yield scope,path.split('/')[0],v[ix]%10-1,labels[:,0]

def learning(base):
    # Log gain at prefix, not the sum over visible prefixes.
    examples=[];null=[]
    for scope,p,x,y in records(base,CORE):
        true=np.flatnonzero((PERM==y).all(1)).item()
        null.append((x-y[:,None])%5)
        for t in range(201):
            a=posterior(x.ravel()[:t],5,8,PERM)
            mass=a/a.sum();N=(a>0).sum()
            g=np.stack([np.bincount(row,weights=mass.astype(float),minlength=5)for row in PERM.T])
            best=g>=g.max(1,keepdims=True)-1.e-14
            val=(best[np.arange(5),y]/best.sum(1))
            hit=(a==a.max())
            fixed=(g>0).sum(1)==1
            assert a[true]>0
            examples.append(dict(person=p,scope=scope,time=t,feasible=N,unique=N==1,
               forced=fixed.sum(),true_bits=np.log2(120*float(mass[true])),
               top_path=hit[true]/hit.sum(),accuracy=val.mean(),current=val[min(t//40,4)],
               before_next=val[t//40]if t<200 and not t%40 else np.nan))
    return pd.DataFrame(examples),np.vstack(null)
def compare(base):
    target=ROOT/'results/S289';target.mkdir(exist_ok=True)
    data=base/'s289';data.mkdir(exist_ok=True)
    a,law=graph_law(5,8)
    print(a,flush=True)
    lin=[]
    for k in [2,3,4,5,8,12]:
        for r in [1,2,4,8,16,32,40,64,128]:
            p,u,m=analytic(k,r)
            lin.append(dict(K=k,r=r,collision=float(p),unique=float(u),mean=float(m)))
    pd.DataFrame(lin).to_csv(target/'law.csv',index=False)
    v,x=learning(base)
    v.to_csv(data/'paths.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    f=v.groupby('time').mean(numeric_only=True)
    f.to_csv(target/'prefix.csv')
    print(f.loc[[0,20,40,80,120,160,180,200]].round(5).to_string())
    end=v.query('time==200')
    np.testing.assert_allclose(end[['unique','accuracy','forced']].mean().astype(float),[.725,.935,4.375])
    h=pd.DataFrame(dict(feasible=np.arange(121),prob=law,expected=40*law,
             observed=end.feasible.value_counts().reindex(np.arange(121),fill_value=0).values))
    h[(h.prob>0)|(h.observed>0)].to_csv(target/'distribution.csv',index=False)
    short=pd.read_csv(base/'s288a/shortcuts.csv')
    rows=[dict(source='iid distractor law',**a)]
    for k in [CORE,VIS]:
        g=short[short.dataset==k]
        values=dict(source=k,K=5,r=8,expected=g.eligible.mean(),unique=g.unique.mean(),
                 forced=g.forced.mean(),exact=g.full_credit.mean(),marginal=g.assignment.mean(),
                 row_only=g.by_count.mean(),bits=np.log2(120/g.eligible).mean())
        rows.append(values)
    q=pd.DataFrame(rows)
    q.to_csv(target/'comparison.csv',index=False);print(q.round(6).to_string(index=False))
    z=diagnose(x)
    z.to_csv(target/'diagnostic.csv',index=False);print(z.round(4).to_string(index=False))
if __name__=='__main__':compare(Path(sys.argv[1]))
