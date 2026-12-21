from pathlib import Path
import numpy as np
import pandas as pd
import sys
from concurrent.futures import ProcessPoolExecutor
from packet_source import examples,jobs
from permutation_clock import native
from order_unknown import decode,canonical,potential

def score(z):
    clock=z.engine()
    prefix,full,cost=decode(clock)
    h=len(prefix.masks)
    # Only after search are the observed labels made available for scoring.
    truth=canonical(z.prompt[:h],z.route)
    regular=truth is not None
    retained=0
    if regular:
        q=np.ones(len(clock.n),int)
        q[:h]=truth
        retained=int(clock.mismatch(q[None,:])[0])
    out=[]
    for stage,s,t in [('last_packet',prefix,h),('end',full,len(z.prompt))]:
        correct=regular and retained>=t
        y=s.positions()
        if correct:assert s.count>0 and np.all((y==0)|(y==truth))
        if z.dataset=='Simulated':assert correct
        units=int(np.count_nonzero(y))
        match=int(np.sum(y==truth)) if regular else 0
        out.append(dict(**z.fields(),stage=stage,regular=regular,runs=1,potential=potential(z.route,h),
            evaluated=cost,orders=s.count,unique=int(s.count==1),unique_ok=int(s.count==1 and correct),
            false_one=int(s.count==1 and not correct),empty=int(s.count==0),tied=int(s.count>1),
            retained=int(correct),positions=h,agreed=units,aligned=match,
            false_positions=units-match if regular else 0,
            fixed_unique=int(potential(z.route,h)==1)))
    return out

def unit(job):return [x for z in examples(job) for x in score(z)]
def run(base,correction,tmp,dest,workers):
    native()
    with ProcessPoolExecutor(workers) as pool:a=pd.DataFrame([x for p in pool.map(unit,jobs(base,correction)) for x in p])
    assert len(a)==2*(475+208+72+1536+3588) and not a.fixed_unique.any()
    dest.mkdir(exist_ok=True,parents=True);tmp.mkdir(exist_ok=True,parents=True)
    a.to_csv(tmp/'sequences.csv.gz',index=False)
    stats=['runs','potential','evaluated','orders','unique','unique_ok','false_one','empty','tied','retained',
           'positions','agreed','aligned','false_positions','fixed_unique']
    key=['dataset','route','axis','regular','stage']
    for label,keys in [('total',key),('program',key+['task'])]:
        g=a.groupby(keys)
        z=g[stats].sum().join(g.person.nunique().rename('people')).join(g.orders.median().rename('median_orders')).join(
            g.orders.max().rename('max_orders'))
        q=a.groupby(keys+['person'])[stats].sum()
        for k,n in [('unique_ok','runs'),('retained','runs'),('aligned','positions')]:
            r=(q[k]/q[n]).groupby(level=keys)
            z['mean_'+k]=r.mean();z['min_'+k]=r.min();z['max_'+k]=r.max()
        z.reset_index().to_csv(dest/(label+'.csv'),index=False)
    a.groupby(key+['orders']).runs.sum().rename('runs').reset_index().to_csv(dest/'solutions.csv',index=False)
    print(a[a.stage=='end'].groupby(key[:-1])[['runs','unique_ok','false_one','empty','tied','retained','positions','agreed','aligned']].sum().to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
