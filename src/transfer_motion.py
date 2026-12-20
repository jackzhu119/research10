"""Reference-independent, unsigned system identification under center-out recording limits."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scalar_motion import discover,normalized,alternatives
from folded_motion import harmonic,standard_corr
from continuous_clock import signflip
from movement_blocks import blocks,LABELS
from stats_common import describe,holm

def match(x,p):
    # x[0] is frame 4. p[0] is the origin, p[k] the position after k updates.
    n=len(p)
    if n<6:return np.empty((0,x.shape[-1])),np.empty((0,2))
    assert len(x)==n-3
    d=np.diff(x[:-1].astype(float),axis=0)
    a=np.diff(p,n=2,axis=0)[3:]
    assert len(a)==len(d)==n-5
    use=np.isfinite(a).all(1)
    return d[use],abs(a[use])

def group(b,r):
    x=[];rev=[];a=[];rows=0
    for i in np.flatnonzero(b.run==r):
        v,y=match(b.steps[i],b.points[i])
        x.append(v);rev.append(v[::-1]);a.append(y)
        rows+=int(len(y)>0)
    n=b.n[b.run==r]
    possible=np.maximum(n-5,0).sum()
    return np.concatenate(x),np.concatenate(rev),np.concatenate(a),dict(person=b.person,visit=b.visit,
        dataset=b.dataset,run=r,block=b.block,pairs=sum(map(len,x)),opportunities=possible,
        trials=len(n),included=rows,too_short=sum(n<6))

def score(groups,sites):
    scores=[]
    for x,rev,y,_ in groups:
        u=normalized(y.max(1))
        vals=[]
        for z in [x,rev]:
            pred=z[:,sites]
            corr=u@normalized(alternatives(pred))
            q=-standard_corr(harmonic(pred),harmonic(y))
            vals.append([*corr,q])
        scores.append(vals)
    return np.mean(scores,axis=0)

def case(job):
    base,ds,p=job
    source=list(blocks(base,ds,[p]))
    cal=[group(b,2) for b in source]
    test=[group(b,3) for b in source]
    model=discover([(x,y.max(1)) for x,_,y,_ in cal])
    null=discover([(q,y.max(1)) for _,q,y,_ in cal])
    train=score(cal,model.sites)
    kind=int(train[0,-1]-train[1,-1]>0)
    held=score(test,model.sites)
    # Observation labels are joined here, never used in inference.
    contact=lambda v:' '.join(LABELS[j] for j in v.sites)
    exact=lambda v:set(contact(v).split())=={'C3','C4'}
    summary=dict(dataset=ds,person=p,correct=exact(model),reversed_correct=exact(null),
            harmonic_choice=kind,order_choice=model.basis,match=bool(kind and exact(model)),
            basis_margin=train[0,-1]-train[1,-1],aligned=held[0,kind],reversed=held[1,kind],
            motion=held[0,kind]-held[1,kind],shape=held[0,-1]-held[1,-1],shape_aligned=held[0,-1])
    return summary,[q[-1] for q in cal+test],(contact(model),contact(null))

def run(base,dest,workers):
    dest.mkdir(exist_ok=True,parents=True)
    inputs=[(base,ds,p) for ds,n in [('Stieger',62),('Wang',8)] for p in range(1,n+1)]
    with ProcessPoolExecutor(max_workers=workers) as pool:out=list(pool.map(case,inputs))
    d=pd.DataFrame([r for r,_,_ in out])
    c=pd.DataFrame([q for _,t,_ in out for q in t])
    details=pd.DataFrame([dict(dataset=r['dataset'],inferred=z[0],reversed=z[1]) for r,_,z in out])
    tab=[]
    for ds,g in d.groupby('dataset'):
        for v in ['motion','shape','basis_margin','aligned','reversed','shape_aligned']:
            row=dict(dataset=ds,metric=v,primary=v in ('motion','shape'),**describe(g[v]))
            row['test_p']=signflip(g[v]) if ds=='Wang' else row['p']
            tab.append(row)
    t=pd.DataFrame(tab)
    for ds in d.dataset.unique():
        idx=(t.dataset==ds)&t.primary
        t.loc[idx,'holm']=holm(t.loc[idx,'test_p'])
    take=d.groupby('dataset').agg(people=('person','size'),correct=('correct','sum'),reversed_correct=('reversed_correct','sum'),
           harmonic_basis=('harmonic_choice','sum'),maximal_basis=('order_choice','sum'),full_match=('match','sum'))
    take.to_csv(dest/'discovery.csv')
    details.groupby(['dataset','inferred','reversed']).size().rename('people').to_csv(dest/'pairs.csv')
    c.groupby(['dataset','run'])[['pairs','opportunities','trials','included','too_short']].sum().to_csv(dest/'coverage.csv')
    t.to_csv(dest/'tests.csv',index=False)
    print(take.to_string())
    print(t[['dataset','metric','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
