"""S114. Real schedule-agnostic tracker and same-trajectory control."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from packet_source import jobs,examples
from permutation_clock import native
from stats_common import describe
import numpy as np
from log_prob import log_student,log_sign,holm_log10
from iid_history import count,twin

def unit(job):
    if job[2]=='Independent':
        return [row for seed in range(job[-1],job[-1]+32) for route in ('H','HH','HV')
                for row in count(*twin(seed,route))]
    return [row for z in examples(job) for row in count(z)]
def run(base,correction,tmp,dest,workers):
    native()
    tests=[j for j in jobs(base,correction) if j[2]!='Simulated']
    tests.extend((base,correction,'Independent',i) for i in range(1,2049,32))
    with ProcessPoolExecutor(workers) as pool:t=pd.DataFrame([q for part in pool.map(unit,tests) for q in part])
    summarize(t,tmp,dest)

def summarize(t,tmp,dest):
    tmp.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    t.to_csv(tmp/'independent.csv.gz',index=False)
    keys=['dataset','route','axis','lag','target']
    fields=['events','correct','axis_hit','mass','supported','singleton','singleton_hit']
    g=t.groupby(keys);s=g[fields].sum().join(g.person.nunique().rename('people'))
    p=t.groupby(keys+['person'])[fields].sum()
    for k in fields[1:]:s['macro_'+k]=(100*p[k]/p.events).groupby(level=keys).mean()
    s=s.reset_index()
    s.to_csv(dest/'total.csv',index=False)
    d=t[(t.dataset=='Independent')&t.target.eq('address')]
    assert len(d)==2048*3*3 and not d.full_reduction.isna().any()
    table=d.groupby(['route','lag']).agg(seeds=('person','nunique'),mean_per_label_bits=('posterior_reduction','mean'),
                 full_sequence_bits=('full_reduction','mean'),mean_survivors=('feasible','mean'),
                 max_survivors=('feasible','max')).reset_index()
    table.to_csv(dest/'information.csv',index=False)
    print(s.pivot(index=['dataset','route','axis','target'],columns='lag',values='macro_correct')[['now','next','end']].round(2))
    print(table.round(3).to_string(index=False))
    effects=[]
    for (route,lag),h in t[t.dataset.eq('Independent')&t.lag.ne('now')].groupby(['route','lag']):
        v=h.pivot(index='person',columns='target',values='correct')
        assert len(v)==2048
        effects.append(dict(route=route,lag=lag,**describe((v.address-v.decoy)*12.5)))
    p=pd.DataFrame(effects).drop(columns=['p','sign_p'])
    p['log10_p']=[log_student(v.estimate*np.sqrt(v.n)/v.sd,v.n-1)/np.log(10) for v in p.itertuples()]
    p['log10_sign_p']=[log_sign(v.positive,v.negative)/np.log(10) for v in p.itertuples()]
    p['log10_holm']=holm_log10(p.log10_p)
    p.to_csv(dest/'primary.csv',index=False)
    print(p[['route','lag','estimate','lo','hi','log10_holm']].round(4).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
