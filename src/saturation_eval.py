"""S134. Check the two-read law on all starting-run prefixes."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from collections import defaultdict
from math import comb,log2
import sys
import numpy as np
import pandas as pd
from last_pair_eval import tasks,shipments,diagnostics
from weight_class import weights,compatible
from saturation import invert

def short():
    rows=[]
    for t in range(1,7):
        for n in product((1,2,3),repeat=t+1):
            if min(n)!=1 or n[-1]<2:continue
            for L in range(2,10):
                seen={}
                for code in range(1<<t):
                    u=weights(n,code,L);key=tuple(tuple(w) for w in u)
                    a=sum(d for j,d in enumerate(n[:-1]) if (code>>j)&1)
                    if key in seen and min(a,sum(n[:-1])-a)<L:
                        return dict(lengths=','.join(map(str,n)),L=L,older=seen[key],other=code,
                               prior=' '.join(map(str,u[0])),after=' '.join(map(str,u[1])))
                    seen[key]=code

def unit(job):
    root,ds,p=job
    rows=[]
    for axis,x,obs,L,step,interp,y in shipments(root,ds,p):
        for t in range(1,len(y)-1):
            terminal=t==len(y)-2
            n,phase,code=diagnostics(x[:t+2],y[:t+2],L)
            sizes=list(map(len,x[:t+1]));valid=int(min(sizes)>=2)
            row=dict(axis=axis,person=p,terminal=int(terminal),phase=phase,events=1,t=t,short=1-valid,min_size=min(sizes))
            w=weights(sizes,code,L)
            if valid:
                r=invert(sizes,L,*w)
                assert r.phase==phase
                cl=r.aliases
                if terminal:assert compatible(sizes,L,*w)==cl
                assert (code|cl.union)==cl.union and (code&cl.common)==cl.common
                eq=comb(r.recent,(code>>(t-r.recent)).bit_count())
                # Holding a count fixed is a different side condition. A duration
                # sum can include multiple count strata. Do not assume ordering.
                group=log2(r.subsets);gap=log2(eq)-group
                row.update(single=int(cl.count==1),histories=cl.count,common=t-cl.mixed.bit_count(),
                    recent=r.recent,free=r.free,group=group,entropy=log2(cl.count),middle=t-r.recent-r.free,
                    different=int(r.subsets>1),equal_log2=log2(eq),diff=gap,
                    fewer=int(eq>r.subsets),more=int(eq<r.subsets),no_more=int(eq==r.subsets))
            else:
                cl=compatible(sizes,L,*w)
                assert (code|cl.union)==cl.union and (code&cl.common)==cl.common
                row.update(short_unique=int(cl.count==1),short_common=t-cl.mixed.bit_count(),short_bits=t)
            rows.append(row)
    return rows

def summary(t,keys):
    g=t.groupby(keys);s=g[['events','short','single','t','common','different','fewer','more','no_more']].sum()
    s['short_unique']=g.short_unique.sum();s['short_common']=g.short_common.sum();s['short_bits']=g.short_bits.sum();s['eligible']=s.events-s.short;s['eligible_bits']=s.t-s.short_bits;s=s.rename(columns={'t':'history_bits'});s['min_packet']=g.min_size.min()
    for k in ['middle','recent','free','group','entropy','equal_log2','diff']:s['avg_'+k]=g[k].mean()
    s['median_count']=g.histories.median()
    return s

def run(root,dest,workers):
    with ProcessPoolExecutor(workers) as pool:t=pd.DataFrame(sum(list(pool.map(unit,tasks(root))),[]))
    dest.mkdir(exist_ok=True,parents=True)
    for label,u in [('all',t),('terminal',t[t.terminal==1])]:
        s=summary(u,['axis','phase'])
        s.to_csv(dest/(label+'.csv'))
        print(label);print(s.round(3).to_string())
    summary(t,['axis','t','phase']).to_csv(dest/'path.csv')
    witness=short();print(witness)
    if witness:pd.DataFrame([witness]).to_csv(dest/'singleton_sample.csv',index=False)

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
