from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from packet_source import jobs,examples
from permutation_clock import native
from stats_common import describe,holm
from anchored import metrics

def unit(job):return [q for z in examples(job) for q in metrics(z)]

def summarize(z,keys):
    fields=['events','supported','named','axis_hit','true_mass','unique','unique_ok']
    t=z.groupby(keys)[fields].sum()
    a=z.groupby(keys+['person'])[fields].sum()
    for k in fields[1:]:t['macro_'+k]=(100*a[k]/a.events).groupby(level=keys).mean()
    return t.reset_index()

def run(base,overlay,tmp,dest,workers):
    native()
    with ProcessPoolExecutor(workers) as pool:z=pd.DataFrame([x for part in pool.map(unit,jobs(base,overlay)) for x in part])
    tmp.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    z.to_csv(tmp/'anchored.csv.gz',index=False)
    keys=['dataset','route','axis','at']
    a=summarize(z,keys)
    b=summarize(z,keys+['slot'])
    a.to_csv(dest/'total.csv',index=False);b.to_csv(dest/'slot.csv',index=False)
    summarize(z,keys+['regular','task']).to_csv(dest/'support.csv',index=False)
    effects=[]
    for ds in ['Stieger','Forenzo']:
        rows=z[(z.dataset==ds)&(z.axis=='2D')&(z.slot==1)]
        g=rows.groupby(['person','at'])[['named','events']].sum()
        score=(100*g.named/g.events).unstack()
        for stage in ['next','end']:
            effects.append(dict(dataset=ds,at=stage,**describe(score[stage]-score['now'])))
    c=pd.DataFrame(effects);c['holm']=holm(c.p);c.to_csv(dest/'primary.csv',index=False)
    for t in [a,b[b.slot==1]]:
        print(t.pivot(index=['dataset','route','axis'],columns='at',values='macro_named')[['before','now','next','packet','end']].round(2).to_string())
    print(c[['dataset','at','estimate','lo','hi','holm']].to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
