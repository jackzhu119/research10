"""S176. Study the sampling grids without reading any performance outcome."""
from pathlib import Path
from math import gcd
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from address_effect_eval import streams
from phase_balanced import distortion,PhaseBalanced
from phase_proof import literal,anti

def coverage(n,L):
    tail=[];N=0
    for j,(p,q) in enumerate(zip(n[::2],n[1::2]),1):
        first=p+q
        tail.append((p,q));N+=first
        while N-sum(tail[0])>=2*L:N-=sum(tail.pop(0))
        m,k=tail[0];b=m+k
        T=min(N,2*L);R=T-N+b;g=gcd(m,k)
        assert 0<R<=b
        error=distortion(m,k,R,T)
        complete=sum(sum(v)**2 for v in tail[1:])
        norm=(complete+R*b)/(2*T*T)
        yield dict(pair=j,all_equal=int(p==q),all_coprime=int(gcd(p,q)==1),filled=int(N>=2*L),
           boundary_g=g,partial=int(R<b),coprime=int(g==1),equal=int(m==k),mass=R/T,error=error,
           loss=error/norm,projected=int(error>0),extra=b-R)

def unit(job):
    root,ds,p=job;out=[]
    for index,(task,axis,x,L,*v) in enumerate(streams(root,ds,p)):
        if task!='MI':continue
        out.extend(dict(dataset=ds,axis=axis,person=p,run=index,**r) for r in coverage(list(map(len,x)),L))
    return out

def verify_rest(source):
    # All 36 packets of the 2048 Hz source. Vary exposure independently of labels.
    with np.load(source/'R041.npz') as v:
        assert v['rate']==2048
        x=v['amp']
    rng=np.random.default_rng(1761);n=rng.integers(1,101,size=len(x));past=[]
    a,b=[PhaseBalanced(750,np.array([[0.,1.],[0.,1.]])) for _ in range(2)]
    err=anti_err=0.
    for i in range(0,len(x),2):
        u,v=x[i,:n[i]],x[i+1,:n[i+1]]
        c,d=anti(len(u),len(v),rng)
        past.append((u,v));a.consume(u);a.consume(v)
        b.consume(u+c[:,None]);b.consume(v-d[:,None])
        err=max(err,np.max(abs(literal(past,750)-a.moments())))
        anti_err=max(anti_err,np.max(abs(a.moments()[:,0]-b.moments()[:,0])))
    assert err<1e-10 and anti_err<1e-10
    return dict(pairs=len(past),moment_error=err,location_error=anti_err)

def run(root,dest,log,workers):
    jobs=[(root/'restore',ds,p) for ds,n in [('Stieger',62),('Shin',10),('Forenzo',25)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:t=pd.DataFrame([r for rows in pool.map(unit,jobs) for r in rows])
    log.mkdir(exist_ok=True,parents=True)
    t.to_csv(log/'grid.csv',index=False)
    keys=['dataset','axis']
    s=t.groupby(keys).agg(people=('person','nunique'),pairs=('person','size'),equal=('all_equal','sum'),
        coprime=('all_coprime','sum'),filled=('filled','sum'),partial=('partial','sum'),changes=('projected','sum'))
    a=t[t.partial==1].groupby(keys).agg(boundary_coprime=('coprime','sum'),boundary_equal=('equal','sum'),
        mean_mass=('mass','mean'),mean_loss=('loss','mean'),max_loss=('loss','max'))
    z=s.join(a)
    z.to_csv(dest/'coverage.csv')
    pd.DataFrame([verify_rest(root/'rest171')]).to_csv(dest/'rate2048.csv',index=False)
    print(z.round(6).to_string())

if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
