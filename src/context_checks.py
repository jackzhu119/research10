"""Cross-check global schedule criterion and first-wedge estimator."""
import numpy as np
import pandas as pd
from pathlib import Path
from context_estimator import schedules,grid,classification,candidates,strata_fit,strata_area
from design_area import contexts,prepare,evaluate,actual,check,exterior,rank
from math import comb
ROOT=Path(__file__).resolve().parents[1]
def survey():
    extra=[grid(2,4),grid(3,3),grid(3,4)]
    for i,(a,b)in enumerate(list(schedules())+extra):
        h=classification(a,b)
        A,C=contexts(a,b)
        assert rank(C)==h['rank']
        if h['rank']<2:continue
        permitted,delset=check(A,C)
        assert permitted==h['possible'],(a,b,h,delset)
        rule=0
        if permitted:
            A,C,z,B=candidates(a,b)
            rule=rank(B)
        yield dict(key=i,left='.'.join(map(str,a)),right='.'.join(map(str,b)),**h,
            deletion=permitted,target_wedges=comb(rank(C),2),first_rank=rule if permitted else None,
            fits=bool(rule==comb(rank(C),2)),witness_size=len(delset)if delset is not None else None)
def stress():
    r=np.random.default_rng(2626)
    x,y=grid(3,4);A,C=contexts(x,y)
    a=prepare(A,C);b=strata_fit(x,y)
    p=4
    z=r.standard_normal((A.shape[1],p))
    z[len(x):]=0
    v=r.standard_normal(z.shape);v[:len(x)]=0
    t=actual(C@z);assert np.isclose(t,strata_area(b,A@z))
    for tag,scale in [('common',1.),('heterogeneous',np.linspace(.1,1.3,len(A))[:,None])]:
        q=A@z+(r.exponential(size=(3200,len(A),p))-1)*scale
        l=evaluate(a,q);u=strata_area(b,q)
        for h in (0,4,25):
            Y=q+h*(A@v)
            m=evaluate(a,Y)if h else l;w=strata_area(b,Y)if h else u
            assert np.max(np.abs(w-u))<1e-6
            for name,g,base in [('ordinary',m,l),('within',w,u)]:
                yield dict(noise=tag,amplitude=h,method=name,draws=len(g),truth=t,mean=g.mean(),sd=g.std(ddof=1),
                    se=g.std(ddof=1)/np.sqrt(len(g)),mse=np.mean((g-t)**2),change=np.max(np.abs(g-base)))
def run():
    dst=ROOT/'results/S316';dst.mkdir(exist_ok=True)
    df=pd.DataFrame(survey());df.to_csv(dst/'structures.csv',index=False)
    print('graph checks',len(df),'feasible',df.possible.sum(),'first success',df.fits.sum(),flush=True)
    print(df[df.possible&~df.fits].groupby('m').size(),flush=True)
    v=pd.DataFrame(stress());v.to_csv(dst/'stress.csv',index=False)
    print(v.round(6).to_string(index=False))
if __name__=='__main__':run()

