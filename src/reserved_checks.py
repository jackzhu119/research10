"""S356. Direct enumeration and original chronological schedules."""
from itertools import product
from math import comb
import pandas as pd
import numpy as np
from reserved_orders import (root_ok,table,last_prob,logprob,conditioned,paths,
                             verify_code,inventory)
from cycle_entropy import law,trails
from cycle_entropy_checks import brute
from replication_design import ROOT,source,TASKS,frames

def exact():
    for r in (1,2):
        a=table(r)
        for root in range(4):
            n=accept=0;err=0.;maxlaw=0.
            for x in brute(a.copy(),root):
                n+=1
                x=np.array(x)
                reserve=[int(x[1+np.flatnonzero(x[:-1]==j)[-1]])for j in range(4)]
                assert root_ok(reserve,root)
                accepted=all(z>=2 for z in reserve)
                accept+=accepted
                if r==2 and not accepted and n%100:continue
                M=a.copy();logu=logr=0.
                for j,k in zip(x[:-1],x[1:]):
                    L=np.array([M[h,1-h%2::2]for h in range(4)])
                    u=conditioned(L,np.array(j),np.array(root)).item()
                    observed=np.array(law(M,j,root))
                    q=observed[2:].sum()/observed.sum()
                    maxlaw=max(maxlaw,abs(q-u))
                    logu+=np.log2(u if k>=2 else 1.-u)
                    if accepted:
                        w=last_prob(L)[j]
                        logr+=np.log2(w if k>=2 else 1.-w)
                    M[j,k]-=1
                err=max(err,abs(logu+np.log2(trails(a,root,root))))
                if accepted:err=max(err,abs(logr+4*np.log2(comb(2*r-1,r))))
            assert n==trails(a,root,root)==8*comb(2*r-1,r)**4
            assert accept==int(root>=2)*n//8
            assert err<1.e-9 and maxlaw<1.e-10
            yield dict(r=r,root=root,all=n,reserved=accept,log_error=err,branch_error=maxlaw)

def assess(k,a,subset):
    y,ps,end=paths(a);r=y.shape[1]//8
    s,b,x,v=inventory(a)
    U=ps['uniform'];R=ps['reserved']
    gap=(logprob(y,R)-logprob(y,U)).sum(axis=1)
    np.testing.assert_allclose(gap,3.,atol=1.e-10)
    np.testing.assert_allclose(logprob(y,R).sum(1),-4*np.log2(float(comb(2*r-1,r))),atol=1.e-10)
    assert np.all(np.sum(end,1)==4)and np.all(y[end]==1)
    for method,p in ps.items():
        L=logprob(y,p)
        yield dict(study=k,sample=subset,method=method,blocks=len(y),positions=y.size,
          initial_c=sum(s[:,0]>=2),final_c=sum(s[:,-1]>=2),last_exit_c=y[end].sum(),
          empirical=y.mean(),forecast=p.mean(),brier=np.mean((y-p)**2),
          score_bits=-L.mean(),per_block=-L.sum(1).mean(),last_forecast=p[end].mean(),
          forced=((p==0)|(p==1)).sum(),accuracy=np.mean(((p>.5)==y)*(p!=.5)+.5*(p==.5)),
          wrong_support=((p==0)&(y==1)|(p==1)&(y==0)).sum(),
          projection_error=max(abs(gap-3.)))
def run():
    verify_code();out=ROOT/'results/S356';out.mkdir(exist_ok=True)
    z=pd.DataFrame(exact());z.to_csv(out/'enumeration.csv',index=False)
    print(z.to_string(index=False))
    d=source();rows=[]
    for k in TASKS:
        t=frames(k,d);n=97 if k=='primeprobe'else 81
        f=t.id.isin(t.id[t.Acc])
        for subset,h in [('all',t),('published',t[f])]:
            rows.extend(assess(k,h.typeCode.to_numpy().reshape(-1,n),subset))
    a=pd.DataFrame(rows);a.to_csv(out/'scores.csv',index=False)
    print(a[a['sample']=='all'][['study','method','blocks','last_exit_c','forecast','score_bits','per_block','forced','accuracy']].round(6).to_string(index=False))
if __name__=='__main__':run()
