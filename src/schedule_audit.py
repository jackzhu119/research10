"""S136. Person-held-out prompt baselines. No features, outcomes or trial lengths."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import sys
from cross_site import all_subjects
from stats_common import describe

def population(root):
    sites={}
    for ds,p,a in all_subjects(root):
        for day in np.unique(a['visit']):
            y=a['y'][a['visit']==day]
            assert len(y)>20 and set(y)=={0,1}
            sites.setdefault((ds,int(day)),{})[p]=y
    return sites

def weights(train,test,prefix):
    # Rows compare independent participants, only the revealed prefix
    # enters the choice. Padded future slots cannot choose a neighbor.
    equal=train[:,:prefix] @ test[:,:prefix].T
    np.fill_diagonal(equal,-np.inf)
    return (equal==equal.max(0)).astype(float).T

def votes(train,test,prefix):
    n=len(train);known=~np.isnan(train)
    if not known[:,:prefix].all() or len(train)!=len(test) or n<2:raise ValueError
    v=np.nan_to_num(train)
    count=v.sum(0)-v
    pooled=(v.sum()-v.sum(1))[:,None]
    near=weights(train,test,prefix)@v
    return dict(majority=count,nearest=near,base=np.broadcast_to(pooled,v.shape))

def evaluate(output,y):
    # Treat unseen indices and all ties as random guesses. Report expected scores.
    ok=np.isfinite(y);z=np.sign(output)
    left=y<0;right=y>0
    a=(left*(1-z)*.5).sum(1);b=(right*(1+z)*.5).sum(1)
    assert left.any(1).all() and right.any(1).all()
    return np.stack((100*(a+b)/ok.sum(1),50*(a/left.sum(1)+b/right.sum(1)),(ok&(z==0)).sum(1)),axis=1)

def one(job):
    (ds,day),people,seed,reps=job
    ids=sorted(people);t=[2*people[i].astype(float)-1 for i in ids]
    y=np.full((len(t),max(map(len,t))),np.nan)
    for j,x in enumerate(t):y[j,:len(x)]=x
    rng=np.random.default_rng(seed)
    prefix=20;part=slice(prefix,None)
    x=y.copy();res={};counts=np.isfinite(y[:,part]).sum(1)
    for b in range(reps+1):
        if b:
            for i,a in enumerate(t):x[i,:len(a)]=np.roll(a,int(rng.integers(len(a))))
        for k,z in votes(x,y,prefix).items():
            v=evaluate(z[:,part],y[:,part])
            if b:res[k][1]+=v/reps
            else:res[k]=[v,np.zeros_like(v)]
    return [dict(dataset=ds,person=p,visit=day,method=k,events=int(counts[i]),
                 accuracy=a[i,0],ba=a[i,1],tied=a[i,2],shift=u[i,1],change=a[i,1]-u[i,1])
            for k,(a,u) in res.items() for i,p in enumerate(ids)]

def run(root,dest,reps):
    data=population(root)
    with ProcessPoolExecutor(4) as ex:
        t=pd.DataFrame(sum(list(ex.map(one,[(k,v,136000+i,reps) for i,(k,v) in enumerate(sorted(data.items()))])),[]))
    rows=[]
    for (ds,k),q in t.groupby(['dataset','method']):
        p=q.groupby('person').mean(numeric_only=True)
        e=describe(p.ba)
        rows.append(dict(dataset=ds,method=k,n=len(p),visits=len(q),events=q.events.sum(),ties=q.tied.sum(),
            ba=e['estimate'],lo=e['lo'],hi=e['hi'],accuracy=p.accuracy.mean(),rotated=p['shift'].mean(),
            difference=p.change.mean(),rotations=reps))
    out=pd.DataFrame(rows)
    dest.mkdir(exist_ok=True,parents=True)
    out.to_csv(dest/'schedule.csv',index=False)
    print(out.pivot_table(index='dataset',columns='method',values=['ba','rotated']).round(2).to_string())
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),512)
