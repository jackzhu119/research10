"""S327/S328. Exact order averages, nonlinear history, simultaneous mixtures."""
from itertools import permutations,product
from math import comb
from pathlib import Path
import pandas as pd
import numpy as np
from sequential_minor import contrasts,matrix,compound,explicit,recipe,cross,admissible
ROOT=Path(__file__).resolve().parents[1]

def response(pi,Z,kind,shocks):
    n=len(pi);v=Z[pi]
    lag=np.zeros_like(v);lag[1:]=v[:-1]
    after=np.zeros_like(v);after[:-1]=v[1:]
    u=np.roll(lag,1,axis=1)
    z=np.roll(after,-1,axis=1)
    t=np.arange(n)[:,None]/n
    base=.9*u+.4*(t-.5)+shocks+np.sin(1.3*np.cumsum(u,axis=0))
    if kind=='adaptive':
        y=[]
        for j in range(n):
            b=base[j]if not j else base[j]+np.sin(y[-1]+y[0])
            y.append(v[j]+b)
        return np.array(y)
    if kind=='anticipation':base+=1.4*z+.6*u*z
    if kind=='interaction':base+=v*(.5*u+.9*t)
    if kind=='hidden':base+=np.roll(z,-1,axis=0)
    return v+base
def stats(accum,truth):
    m=accum.mean(0)
    den=np.linalg.norm(truth)
    return dict(bias=np.linalg.norm(m-truth)/den,
        risk=np.mean(np.sum((accum-truth)**2,axis=(-2,-1)))/den**2,
        cross_bias=np.sum(m*m)/den**2-1)
def exercise(dst):
    rng=np.random.default_rng(32706)
    details=[]
    for n,modes in [(5,['past','adaptive','anticipation','interaction','hidden']),(6,['past','anticipation'])]:
        p=4
        Z=rng.normal(size=(n,p));Z-=Z.mean(0)
        for mode in modes:
            vals={}
            shocks=rng.normal(size=(n,p))
            for h0 in permutations(range(n)):
                pi=np.array(h0)
                Y=response(pi,Z,mode,shocks)
                A=Y[np.argsort(pi)]
                x=matrix(pi,Y)
                a=matrix(pi,Y,anchor=True)
                for k in (1,2,3,4):
                    def add(key,t):
                        vals.setdefault((key,k),[]).append(t)
                    add('ordinary',compound(A-A.mean(0),k))
                    add('forward',compound(x,k))
                    if k<n-1:add('anchor',compound(a,k)*comb(n-1,k)/comb(n-2,k))
                    if k<=(n-1)//2:
                        add('guard1',explicit(pi,Y,k,1))
                        add('guard1_first',explicit(pi,Y,k,1,first=True))
                    if k==1:add('guard2',explicit(pi,Y,k,2))
            for (method,k),rows in vals.items():
                v=stats(np.stack(rows),compound(Z,k))
                predicted=(mode in ('past','adaptive') and method!='ordinary')or(
                    mode=='anticipation'and method.startswith('guard'))or(mode=='hidden'and method=='guard2')
                if predicted:assert v['bias']<5.e-12,(mode,n,k,method,v)
                details.append(dict(n=n,response=mode,k=k,method=method,orders=len(rows),guarantee=predicted,**v))
    d=pd.DataFrame(details);d.to_csv(dst/'permutations.csv',index=False)
    print('order means',len(d),d.guarantee.sum(),d[d.guarantee].bias.max(),flush=True)
    print(d[(d.k==2)&(d.n==5)&(d.method.isin(['ordinary','forward','guard1']))][['response','method','bias','cross_bias','risk']].round(5).to_string(index=False))
def finite(dst):
    # Correlated errors are computed recursively with independent Bernoulli
    # innovations. The error in each draw is centered at the CURRENT label.
    r=np.random.default_rng(32707)
    n=4;p=3
    logits=r.uniform(.1,.8,n)
    Z=r.normal(size=(n,p));A=Z-Z.mean(0)
    E=r.normal(size=(n,n,p))
    rows=[]
    for mode in ('forecast','no_control','bad'):
        q=[];weight=[];ident=0.
        for pi0 in permutations(range(n)):
            pi=np.array(pi0)
            U=contrasts(pi);mat=U.T@U
            np.testing.assert_allclose(mat,np.diag(np.arange(n,1,-1)/np.arange(n-1,0,-1)),atol=1.e-12)
            for z in product([0,1],repeat=n):
                t=[];control=[];loss=0.
                for j,i in enumerate(pi):
                    b=.7*np.sin(np.sum(t,0))+.32*j if t else np.ones(p)
                    f=Z[pi[j:]].mean(0)+b
                    y=Z[i]+b+(z[j]-logits[i])*E[j,i]
                    c=f if mode=='forecast'else np.zeros(p)
                    if mode=='bad':c=.1*Z[i]
                    t.append(y);control.append(c)
                    if j<n-1:
                        delta=y-c-Z[i]+Z[pi[j:]].mean(0)
                        loss+=mat[j,j]*(delta@delta)
                F=matrix(pi,np.stack(t),np.stack(control));q.append(F)
                weight.append(np.prod(np.where(z,logits[pi],1-logits[pi])))
                ident=max(ident,abs(((F-A)**2).sum()-loss))
        w=np.array(weight)/sum(weight);q=np.stack(q)
        for k in (1,2,3):
            h=compound(q,k);truth=compound(A,k)
            error=np.linalg.norm(np.einsum('r,rij->ij',w,h)-truth)
            rows.append(dict(mode=mode,k=k,atoms=len(w),bias_norm=error,
               mse=w@((h-truth)**2).sum((1,2)),max_identity_error=ident))
            if mode!='bad':assert error<1.e-10
        assert ident<2.e-10
    v=pd.DataFrame(rows);v.to_csv(dst/'finite.csv',index=False)
    print(v[['mode','k','bias_norm','mse']].round(6).to_string(index=False))
def speed(dst):
    r=np.random.default_rng(32803);logs=[]
    for n,p in [(5,2),(8,4),(12,6),(17,3)]:
        for h in range(min(4,(n-1)//2)):
            for t in range(4):
                a,b=r.permutation(n),r.permutation(n)
                x,y=r.normal(size=(2,n,p))
                g=t%2 if n>=2*h+4 else 0
                u=recipe(a,x,h,g);v=recipe(b,y,h,g)
                q=cross(u,v)
                for k in [1,2]:
                    aa=explicit(a,x,k,h,g);bb=explicit(b,y,k,h,g)
                    value=np.sum(aa*bb)
                    np.testing.assert_allclose(q[k-1],value,atol=1.e-9,rtol=1.e-10)
                    logs.append(dict(n=n,p=p,h=h,start=g,k=k,terms=len(admissible(n,h,k,g)),
                           value=value,error=abs(value-q[k-1])))
    pd.DataFrame(logs).to_csv(dst/'operators.csv',index=False)
    print('fast kernels',len(logs),max(v['error']for v in logs))
if __name__=='__main__':
    d=ROOT/'results/S327';d.mkdir(exist_ok=True)
    exercise(d);finite(d);speed(d)

