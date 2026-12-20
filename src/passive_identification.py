"""Test whether a recovered passive law distinguishes recording conditions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pandas as pd
from scalar_motion import discover,measure
from continuous_clock import mapping,read,manifest,group,support,signflip,ROOT,LABELS
from stats_common import describe,holm

def scalar(series,lag):
    out=[]
    for s,e in zip(series.starts,series.stops,strict=True):
        t=support(s,e,[lag-25,lag,lag+25])
        y=series.cursor[t]-2*series.cursor[t-1]+series.cursor[t-2]
        r=abs(y).max(1)
        x=tuple(series.amp[t-d]-series.amp[t-d-1] for d in [lag,lag+25,lag-25])
        out.append((x,r))
    return out

def inputs(data,which=0):
    return [(x[which],y) for x,y in data]

def report(model,split,order,replicate):
    w=model.matrix()
    expected=mapping()
    true=np.where(np.any(expected,axis=0))[0]
    m=abs(w@expected.T)/np.linalg.norm(expected,axis=1)
    exact=max(np.diag(m).mean(),np.diag(m[:,::-1]).mean())
    return dict(split=split,timing=order,replicate=replicate,sites=' '.join(LABELS[j] for j in model.sites),
            both=np.array_equal(true,model.sites),basis=['direct','sumdiff'][model.basis],
            cosine=exact,metric_tie=bool(model.values[0]==model.values[1]),
            direct=model.values[0],sumdiff=model.values[1],euclidean=model.values[2],**dict(zip(LABELS,model.coef)))

def evaluate(job):
    base,r,lag,model=job
    r=SimpleNamespace(**r)
    z=scalar(read(base,r),lag)
    obs,score=measure(z,model)
    return dict(person=r.person,group=group(r.visit,r.mode),mode=r.mode,visit=r.visit,run=r.run,
             concentration=score[model.basis],alternate=score[1-model.basis],euclidean=score[2],
             raw=obs[model.basis],direct=score[0],sumdiff=score[1])

def comparisons(d):
    s=d.groupby(['person','group'])[['concentration','alternate']].mean()
    a=s.concentration.unstack()
    other=s.alternate.unstack()
    ranks=[]
    for p,z in d.groupby('person'):
        x=z[z.group=='Click'].concentration.to_numpy()
        y=z[z.group=='Other'].concentration.to_numpy()
        assert len(x)==len(y)==6
        ranks.append(.5+.5*np.sign(x[:,None]-y).mean())
    out=[]
    for key,v in [('rest',a.Chance),('rest_basis',a.Chance-other.Chance),
             ('active_contrast',a.Click-a.Other),('AUC_above_half',np.array(ranks)-.5),
             ('rest_vs_later_rest',a.Chance-a.VirtualRest)]:
        assert len(v)==8
        vals=describe(v)
        if not np.isfinite(vals['p']):vals['p']=None
        out.append(dict(contrast=key,exact=signflip(v),**vals))
    df=pd.DataFrame(out)
    df['holm_exact']=holm(df.exact)
    return df

def run(base,dest,workers):
    dest.mkdir(exist_ok=True,parents=True)
    lag=pd.read_csv(ROOT/'results/S58/clock.csv').query('selected').lag.item()
    assert lag==1
    table=manifest()
    first=table[(table.visit==1)&(table['mode']=='Chance')].sort_values('person')
    assert list(first.person)==list(range(1,11))
    discovery=[]
    for row in first[:2].itertuples():discovery+=scalar(read(base,row),lag)
    model=discover(inputs(discovery))
    held=table[table.person>=3]
    assert len(held)==520
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(evaluate,[(base,r,lag,model) for r in held.to_dict('records')],chunksize=5))
    # Names and any template comparison are withheld until the deployment score is complete.
    rows=[report(model,'train','aligned',0),report(discover(inputs(discovery,1)),'train','shifted',0)]
    for j,row in enumerate(first[2:].itertuples(),1):
        z=scalar(read(base,row),lag)
        for k,order in enumerate(['aligned','shifted']):
            rows.append(report(discover(inputs(z,k)),'held_single',order,j))
    v=pd.DataFrame(rows)
    d=pd.DataFrame(results)
    by=['concentration','alternate','euclidean','raw','direct','sumdiff']
    g=d.groupby(['person','group'])[by].mean().groupby('group').mean()
    arms=d.groupby(['person','visit','mode'])[by].mean().groupby(['visit','mode']).mean()
    support=d.groupby('group').agg(files=('run','size'),people=('person','nunique'))
    g=g.join(support)
    t=comparisons(d)
    for label,x in [('discovery',v),('summary',g.reset_index()),('arms',arms.reset_index()),('tests',t)]:
        x.to_csv(dest/(label+'.csv'),index=False)
    print(v.iloc[:,:11].round(4).to_string(index=False))
    print(g.round(5).to_string())
    print(t[['contrast','estimate','lo','hi','positive','holm_exact']].round(5).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
