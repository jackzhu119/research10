from pathlib import Path
from itertools import product
import pandas as pd
import numpy as np
import sympy as sy
from spectral_boundary import *
from response_area import exterior
out=Path(__file__).resolve().parents[1]/'results/S306'
def exact_box():
    rows=[]
    for q,m in product(range(1,6),range(1,4)):
        x=sy.symbols('x:'+str(q))
        values=newton(x,q);exps=box(q,m)
        assert len(exps)==comb(q+m,q)
        for a in exps:
            p=sy.Poly(sy.prod(values[j]for j in factors(a)),*x)
            if p.terms()[0]!=(a,1) or max(p.degree_list())>m:raise ArithmeticError(a)
        rows.append(dict(q=q,max_factors=m,runs=2*m,coordinates=len(exps),leading_errors=0))
    pd.DataFrame(rows).to_csv(out/'basis.csv',index=False)

def exact_bias():
    rng=np.random.default_rng(2306)
    rows=[]
    for t,k in [(3,5),(3,2),(4,4),(5,3),(6,12),(8,5)]:
        z=rng.normal(size=(t,k));z-=z.mean(0)
        e=rng.normal(size=(2,t,k))
        words=np.array(list(product((-1.,2.),repeat=2*t))).reshape(-1,2,t,1)
        p=np.prod(np.where(words>0,1/3,2/3),axis=(1,2,3))
        x=z+words*e;x-=x.mean(-2,keepdims=True)
        v=metrics(x[:,0],x[:,1])
        ref=metrics(z,z)
        diff=p@v-ref
        noise=(v[:,0]-ref[0])**2@p
        err=max(abs(diff-[0,noise,noise,0]))
        assert err<1.e-10
        rows.append(dict(T=t,K=k,atoms=len(p),trace=ref[0],power=ref[2],area=ref[3],
                       variance=noise,square_bias=diff[1],power_bias=diff[2],area_error=diff[3],err=err))
    q=pd.DataFrame(rows)
    q.to_csv(out/'bias_identity.csv',index=False);print(q.round(5).to_string(index=False))
def synthetic():
    rows=[]
    rng=np.random.default_rng(777306)
    for t,k in [(8,24),(24,8)]:
        for typ in ('flat','one','three','full'):
            r={'flat':0,'one':1,'three':3,'full':min(t-1,k)}[typ]
            if r:
                a=rng.normal(size=(t,r))
                u=np.linalg.qr(a-a.mean(0))[0]
                v=np.linalg.qr(rng.normal(size=(k,r)))[0]
                z=np.sqrt(t/r)*(u@v.T)
            else:z=np.zeros((t,k))
            ref=metrics(z,z)
            for noise in ('normal','skew','row_correlated','reused'):
                samples=[]
                for _ in range(80):
                    s=(250,4,t,k)
                    fixed=rng.normal(size=(1,1,k))
                    a=(rng.normal(size=s)if noise=='normal'else (rng.exponential(size=s)-1))
                    a*=.5
                    if noise=='row_correlated':a+=rng.normal(size=(250,4,1,k))*np.linspace(-1,1,t)[:,None]
                    if noise=='reused':a+=rng.normal(size=(250,1,t,k))
                    x=z+a+rng.normal(size=(250,4,1,k))*3
                    samples.append(moments4(x))
                v=np.vstack(samples)
                truth=np.r_[ref,ref[1:]]
                for j,name in enumerate(NAMES):
                    w=v[:,j];se=w.std(ddof=1)/np.sqrt(len(w))
                    rows.append(dict(T=t,K=k,signal=typ,noise=noise,draws=len(w),metric=name,target=truth[j],
                     mean=w.mean(),se=se,sd=w.std(ddof=1),bias=w.mean()-truth[j],z_error=(w.mean()-truth[j])/se,
                     positive=(w>0).mean(),rmse=np.sqrt(np.mean((w-truth[j])**2))))
    q=pd.DataFrame(rows);q.to_csv(out/'simulation.csv',index=False)
    print(q.pivot_table(index='noise',columns='metric',values='z_error',aggfunc=lambda x:max(abs(x))).round(3).to_string())
if __name__=='__main__':
    out.mkdir(exist_ok=True)
    exact_box();exact_bias();synthetic()
