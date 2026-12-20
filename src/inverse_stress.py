"""S43. Subject deletion stability and same-request timing mismatches."""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
from inverse_projection import Design,solve,unit,cosines,score,orient,agree,project,edges,ORIENTATIONS
from invert import datasets,plans
from terminal_order import MODELS
from stream_input import ROOT
from controller import MAPS

def permute(data,n,cmd,seed):
    p=np.arange(len(n))
    rng=np.random.default_rng(seed)
    order=data.block*10+cmd
    for name in np.unique(order[data.early]):
        rows=np.where((order==name)&data.early)[0]
        p[rows]=rng.permutation(rows)
    assert np.array_equal(cmd[p],cmd) and np.array_equal(data.block[p],data.block)
    assert np.array_equal(data.early[p],data.early)
    temp=data.g*(n[p]/n)[:,None,None]
    return Design(temp,data.cov,data.block,data.early),float((n[p]!=n)[data.early].mean())

def worker(job):
    design,n,cmd,seed,tag,j=job
    fraction=0.
    if tag=='mismatch':
        design,fraction=permute(design,n,cmd,seed*100+j)
    best,runs=solve(design,seed)
    w=best['w']
    names,counts=orient(project(design,w),cmd,design.early)
    return dict(stress=tag,replicate=j,changed=fraction,fit_cost=best['cost'],winner=best['start'],
                successes=sum(s['success'] for s in runs),w=w,orientation=names,votes=counts.max())

def jobs(train,mode,seed):
    d=train.design(mode)
    yield (d,train.n,train.cmd,seed,'full',0)
    for j,p in enumerate(np.unique(train.person)):
        ids=train.person!=p
        yield (d.subset(ids),train.n[ids],train.cmd[ids],seed,'delete',j)
    for j in range(64):
        yield (d,train.n,train.cmd,seed,'mismatch',j)

def evaluate(key,train,test,ref,seed,pool,prior):
    rows=[];coefs=[]
    task=key['task']
    use=prior[(prior.dataset==key['dataset'])&(prior.task==task)&(prior.fit==ref)&(prior.split==key['split'])]
    trg=test.design(ref);u=test.actual
    good=u>0
    oracle=np.asarray(MAPS['sum' if task=='MIOSA' else task])
    text=unit(np.asarray(MAPS[task]))
    actual=unit(oracle)
    models={k:train.design(k) for k in MODELS}
    original=None
    for res in pool.imap(worker,jobs(train,ref,seed)):
        w=res.pop('w');choices=res.pop('orientation')
        inferred=project(trg,w)
        if original is None:
            assert res['stress']=='full' and len(choices)==1
            base_w=choices[0].T@w
            original=edges(inferred@choices[0])
            np.testing.assert_allclose(res['fit_cost'],use.iloc[0].objective,atol=1e-10)
        selected='na';margin=np.nan
        if res['stress']!='mismatch':
            keep=np.ones(len(train.n),bool) if res['stress']=='full' else train.person!=np.unique(train.person)[res['replicate']]
            costs={k:score(t.subset(keep),w) for k,t in models.items()}
            selected=min(costs,key=costs.get)
            margin=min(t for k,t in costs.items() if k!=ref)-costs[ref]
        accuracy=100*agree(inferred,u,choices)[good].mean()
        agreement=100*agree(inferred,original,choices)[good].mean()
        blind=100*agree(inferred,u,ORIENTATIONS)[good].mean()
        assert np.isclose(blind,25.)
        weights=np.stack([t.T@w for t in choices])
        signed_cosine=(weights*actual).sum(2)
        angle=np.rad2deg(np.arccos(np.clip((weights*base_w).sum(2),-1,1)))
        rows.append(dict(**key,**res,reference=ref,still_best=selected,alternative_gap=margin,
            cosine=cosines(w,oracle).mean(),cosine_min=cosines(w,oracle).min(),
            oriented_x=signed_cosine[:,0].mean(),oriented_y=signed_cosine[:,1].mean(),
            literal_x=(weights[:,0]@text[0]).mean(),angle_max=angle.max(),
            ties=len(choices),test_cost=score(trg,w),test_pooled=accuracy,unchanged=agreement,unnamed_pooled=blind))
        if res['stress']!='mismatch':
            for oi,wt in enumerate(weights):
                for j,vec in enumerate(wt):
                    coefs.append(dict(**key,stress=res['stress'],replicate=res['replicate'],orientation=oi,
                                  axis='xy'[j],**dict(zip(['C3','C4','P3','P4','PZ','POZ'],vec))))
    return rows,coefs

def run(base,dest,processes):
    dest.mkdir(exist_ok=True,parents=True)
    ref=pd.read_csv(ROOT/'results/S42/fits.csv')
    records=[];weights=[]
    with Pool(processes) as pool:
        for plan in plans(datasets(base,pool)):
            if plan[0]['split']!='primary':continue
            rows,coefs=evaluate(*plan,pool,ref)
            records.extend(rows);weights.extend(coefs)
    d=pd.DataFrame(records)
    assert sum(d.stress=='mismatch')==384 and sum(d.stress=='delete')==86
    d.to_csv(dest/'refits.csv',index=False)
    pd.DataFrame(weights).to_csv(dest/'weights.csv',index=False)
    summary=[]
    for (ds,t,k),g in d.groupby(['dataset','task','stress']):
        summary.append(dict(dataset=ds,task=t,stress=k,n=len(g),tie_cases=sum(g.ties>1),
           ref_retained=sum(g.reference==g.still_best) if k!='mismatch' else np.nan,changed=g.changed.mean(),
           cosine=g.cosine.mean(),cosine_min=g.cosine_min.min(),angle_max=g.angle_max.max(),min_x=g.oriented_x.min(),
           max_literal_x=g.literal_x.max(),cost=g.test_cost.mean(),acc=g.test_pooled.mean(),unoriented=g.unnamed_pooled.mean(),
           minimum=g.test_pooled.min(),maximum=g.test_pooled.max(),agreement_min=g.unchanged.min()))
    q=pd.DataFrame(summary)
    q.to_csv(dest/'summary.csv',index=False)
    print(q[['dataset','task','stress','n','ref_retained','cosine','angle_max','cost','acc','minimum','maximum']].round(3).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1)
