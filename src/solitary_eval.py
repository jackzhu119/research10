"""S170. Compare equivalence relations by explicit bijections."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import random,sys
import pandas as pd
from solitary import exposed,literal,project

def verify(lengths,k,L,times,omit=False):
    m=len(lengths)
    masks=[];exceptions=0
    for t in times:
        r=exposed(lengths,k,L,t)
        if t>k and lengths[t][0]==1 and sum(max(a) for a in lengths[:t+1])<L:
            assert not r&(1<<t)
            exceptions+=1
        masks.append(r)
    if omit:
        z=0
        for r in masks:z|=r
        masks=[z]
    pred=[{} for _ in masks]
    for code in range(1<<m):
        rows=list(literal(lengths,code,L))
        obs=[rows[t] for t in times]
        if omit:obs=[tuple(obs)]
        for r,d,h in zip(masks,pred,obs,strict=True):
            c=project(code,k,r)
            if d.setdefault(c,h)!=h:raise AssertionError(('missed separator',lengths,k,L,r,code))
    for r,d in zip(masks,pred,strict=True):
        if len(set(d.values()))!=len(d) or len(d)!=1<<r.bit_count():
            raise AssertionError(('extra separator',lengths,k,L,r))
    return Counter(histories=1,observations=len(times),partitions=len(masks),assignment_rows=len(masks)*(1<<m),
        classes=sum(len(q) for q in pred),unit_exception=exceptions,empty=sum(not a for a in masks))

def small(job):
    m,L=job;stats=Counter()
    for k in range(m):
        for base in product((1,2,3),repeat=m-1):
            a=[(v,v) for v in base]
            for p,q in product(range(1,5),repeat=2):
                if p==q:continue
                n=a[:k]+[(p,q)]+a[k:]
                stats.update(verify(n,k,L,range(m)))
    return dict(pairs=m,L=L,**stats)

def large(seed):
    rnd=random.Random(170+seed);stats=Counter()
    for _ in range(12):
        m=rnd.randint(4,9);k=rnd.randrange(m);L=rnd.randint(2,760)
        n=[(v,v) for v in rnd.choices(range(1,172),k=m)]
        n[k]=tuple(rnd.sample(range(1,192),2))
        times=sorted(rnd.sample(range(m),rnd.randint(1,m)))
        stats.update(verify(n,k,L,times,True))
    return dict(batch=seed,**stats)

def run(dest,workers):
    dest.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(workers) as pool:
        s=pd.DataFrame(pool.map(small,product(range(1,6),range(2,13))))
        r=pd.DataFrame(pool.map(large,range(40)))
    for k,t,key in [('complete',s,['pairs','L']),('omitted',r,['batch'])]:
        t.sort_values(key).to_csv(dest/(k+'.csv'),index=False)
        print(k,t.drop(columns=key).sum().to_dict())
    n=[(99,99)]*18;n[8]=(100,98)
    z=[exposed(n,8,750,t) for t in range(18)]
    assert z==[0]*8+[1<<i for i in range(1,8)]+[0]*3
    pd.DataFrame(dict(after_pair=range(1,19),mask=z,
        identified_pair=[x.bit_length() if x else None for x in z])).to_csv(dest/'fixed.csv',index=False)

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
