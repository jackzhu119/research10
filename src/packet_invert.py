"""S109. Exact set coverage in complete prompt permutations."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import sys
from packet_source import examples,jobs
from permutation_clock import compare,native

def one(z):
    clock=z.engine();w=2*clock.dim
    total=len(z.prompt);ok=0;observations=[];out=[]
    for a in range(0,total-w+1,w):
        truth=z.prompt[a:a+w]
        if sorted(truth)!=list(range(1,w+1)):continue
        ok+=1
        order,labels,until=compare(clock,z.prompt,a)
        actual=np.flatnonzero(np.all(order==truth,axis=1)).item()
        for label,n in [('first',a+1),('end',a+w),('next',min(a+2*w,total)),('all',total)]:
            chosen=until>=n
            literal=int(chosen.sum());q=literal//(2 if z.route=='HH' else 1)
            stay=bool(chosen[actual])
            out.append(dict(**z.fields(),position=a+1,stage=label,packets=1,distinct=q,orders=literal,
                retained=int(stay),empty=int(q==0),ambiguous=int(q>1),false_one=int(q==1 and not stay),
                unique=int(q==1 and stay),wrong_nonempty=int(q>0 and not stay),
                unique_full=int(literal==1 and stay),frozen_unique=0,seen=n-a))
    sample=dict(**z.fields(),runs=1,trials=total,positions=total//w,balanced=ok,irregular=total//w-ok,tail=total%w)
    return out,sample

def unit(job):
    records=[];audit=[]
    for v in examples(job):
        a,b=one(v)
        records.extend(a);audit.append(b)
    return records,audit
def run(base,correction,tmp,dest,workers):
    native()
    with ProcessPoolExecutor(workers) as pool:pairs=list(pool.map(unit,jobs(base,correction)))
    z,a=[pd.DataFrame([row for part in results for row in part]) for results in zip(*pairs,strict=True)]
    assert z.shape[0]==4*a.balanced.sum()
    assert z[z.stage=='first'].unique.sum()==0
    assert z[z.route=='HH'].unique_full.sum()==0
    assert z[z.dataset=='Simulated'].retained.all()
    assert a.groupby('dataset').runs.sum().to_dict()=={'Forenzo':475,'Kim':208,'Kim_practice':72,'Simulated':1536,'Stieger':3588}
    tmp.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    z.to_csv(tmp/'packet_order.csv.gz',index=False)
    a.to_csv(tmp/'packet_schedule.csv.gz',index=False)
    key=['dataset','axis','route']
    cols=['packets','retained','empty','ambiguous','false_one','unique','wrong_nonempty','unique_full','frozen_unique']
    a.groupby(key+['task'])[['runs','trials','positions','balanced','irregular','tail']].sum().reset_index().to_csv(dest/'schedule.csv',index=False)
    for file,keys in [('total',key+['stage']),('by_task',key+['task','stage']),('by_position',key+['position','stage'])]:
        g=z.groupby(keys);s=g[cols].sum().join(g.person.nunique().rename('people'))
        q=z.groupby(keys+['person'])[cols].sum()
        for var in ['retained','unique','unique_full','false_one']:
            r=(q[var]/q.packets).groupby(level=keys)
            s['macro_'+var]=r.mean()
            s['minimum_'+var]=r.min()
            s['maximum_'+var]=r.max()
        s.reset_index().to_csv(dest/(file+'.csv'),index=False)
    print(a.groupby(key)[['runs','positions','balanced','irregular','tail']].sum().to_string())
    print(z[z.stage.isin(['end','all'])].groupby(key+['stage'])[cols[:-1]].sum().to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
