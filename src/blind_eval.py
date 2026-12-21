"""S111. Label-free one-step tracking and synthetic posterior information."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from blind_clock import Blind,condition,emit,library
from order_unknown import potential,decode
from packet_source import jobs,examples
from native_signal import Axes
from permutation_clock import native
from stats_common import describe,holm

def online(packets,route,initial):
    """No prompts, reached side, visit, identity or known future length in this call."""
    h=Blind(route,initial)
    holds=[]
    for x in packets:
        states=h.states()
        pooled=h.pooled()
        average=condition(states)
        point=average if average is not None else pooled
        # All parameter estimates for this trial have been computed from earlier trials only.
        frozen=np.stack([point,pooled,h.initial])
        emitted=emit(frozen,x)
        votes=h.complete(x)
        holds.append((average is None,emitted,votes))
    return holds

def one(z):
    result=online(z.packets,z.route,z.initial)
    labels=z.prompt;actual=z.edge
    h=Axes(z.initial,z.route);rows=[]
    supported=True;bits=0.
    for i,((fallback,emitted,votes),x,k,target) in enumerate(zip(result,z.packets,labels,actual,strict=True),1):
        oracle=emit(np.array([h.affine()]),x)[0]
        h.consume(k,x)
        record={'slot':i,'events':1,'support':int(not fallback),'fallback':int(fallback)}
        truth=np.array([target,len(x)])
        for name,p in zip(('average','pooled','fixed','oracle'),[*emitted,oracle],strict=True):
            edge,tick=p==truth
            record[name]=int(edge and tick)
            record[name+'_tick']=int(tick);record[name+'_edge']=int(edge)
        ok=votes[:,1]==len(x)
        if not ok.any():supported=False
        if supported:bits-=np.log2(ok.mean())
        vote=bool(len(votes) and np.all(votes==votes[0]) and votes[0,1]>0)
        record.update(unanimous=int(vote),unanimous_correct=int(vote and np.array_equal(votes[0],truth)),
                      joint_mass=float(np.all(votes==truth,1).mean()) if len(votes) else 0.,
                      clock_mass=float(ok.mean()) if len(votes) else 0.,prior_count=len(votes))
        rows.append(record)
    # Conditional information exactly under independent input law. Check by a different engine.
    _,full,_=decode(z.engine())
    assert supported==(full.count>0)
    size=potential(z.route,len(z.packets))
    if supported:np.testing.assert_allclose(bits,np.log2(size/full.count),rtol=0,atol=1e-10)
    if z.dataset=='Simulated':assert supported
    return (pd.DataFrame(rows).assign(**z.fields()),
            dict(**z.fields(),runs=1,supported=int(supported),constraints_bits=bits if supported else np.nan,
                 possible_log2=np.log2(size),survivors=full.count))

def unit(job):
    pairs=[one(z) for z in examples(job)]
    return pd.concat([x[0] for x in pairs],ignore_index=True),[x[1] for x in pairs]

def summarize(z,groups):
    g=z.groupby(groups)
    stats=list(z.columns[z.columns.get_loc('events'):z.columns.get_loc('prior_count')])
    s=g[stats].sum().join(g.person.nunique().rename('people'))
    p=z.groupby(groups+['person'])[stats].sum()
    for k in ('average','pooled','oracle','fixed','support','unanimous'):
        v=p[k]/p.events
        s['macro_'+k]=v.groupby(level=groups).mean()
    return s.reset_index()

def run(base,correction,tmp,dest,workers):
    native();library()
    with ProcessPoolExecutor(workers) as pool:parts=list(pool.map(unit,jobs(base,correction)))
    z=pd.concat([q[0] for q in parts],ignore_index=True)
    u=pd.DataFrame([x for q in parts for x in q[1]])
    assert len(u)==5879 and len(z)==sum(len(q[0]) for q in parts)
    dest.mkdir(parents=True,exist_ok=True);tmp.mkdir(parents=True,exist_ok=True)
    z.to_csv(tmp/'tracking.csv.gz',index=False);u.to_csv(tmp/'information.csv.gz',index=False)
    groups=['dataset','route','axis']
    t=z[z.slot>1]
    summary=summarize(t,groups)
    summary.to_csv(dest/'total.csv',index=False)
    summarize(t,groups+['task']).to_csv(dest/'program.csv',index=False)
    summarize(z,groups+['slot']).to_csv(dest/'positions.csv',index=False)
    s=u.groupby(groups).agg(runs=('runs','sum'),supported=('supported','sum'),potential_log2=('possible_log2','mean'),
                  mean_reduction_bits=('constraints_bits','mean'),median_reduction_bits=('constraints_bits','median'),
                  min_reduction_bits=('constraints_bits','min'),max_reduction_bits=('constraints_bits','max')).reset_index()
    s.to_csv(dest/'constraints.csv',index=False)
    contrasts=[]
    for ds in ['Forenzo','Stieger']:
        d=t[(t.dataset==ds)&(t.axis=='2D')].groupby('person')[['average','pooled']].mean()
        contrasts.append(dict(dataset=ds,**describe(100*(d.average-d.pooled))))
    c=pd.DataFrame(contrasts);c['holm']=holm(c.p);c.to_csv(dest/'primary.csv',index=False)
    print(summary[['dataset','route','axis','events','average','pooled','fixed','oracle','fallback',
                      'unanimous','unanimous_correct','macro_average','macro_pooled']].round(4).to_string(index=False))
    print(c[['dataset','n','estimate','lo','hi','p','holm']].to_string(index=False))
    print(s[s.dataset=='Simulated'].round(3).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
