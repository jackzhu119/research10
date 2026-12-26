"""S311. Contraction, estimator-space and risk tests, no real-array tuning."""
from itertools import permutations,product
from pathlib import Path
import numpy as np
import pandas as pd
from complete_moment import grams,average,plan,quartic,restricted
from population_spectrum import parts,cycles,group_power
from null_variance import estimate,score,variance,target,coeff,all_orders
ROOT=Path(__file__).resolve().parents[1]
def enumeration(k,n,p):
    r=np.random.default_rng(262000+1000*k+10*n+p)
    x=r.normal(size=(n,p));y=r.normal(size=(n,p))
    order=np.array(list(permutations(range(n),2*k)))
    z=grams((k,),x,y,'symmetric');cache={}
    a=x[order];b=y[order]
    rows=[]
    for h in parts(k):
        direct=cycles(a,b,h).mean()
        sym=[]
        for swap in product([0,1],repeat=k):
            mask=np.repeat(swap,2)[None,:,None]
            u=cycles(np.where(mask,b,a),np.where(mask,a,b),h).mean()
            sym.append(u)
        t=average(z,h,'directed',cache)
        s=average(z,h,'symmetric',cache)
        other=group_power(a,b,k).mean()if len(h)==1 else np.nan
        if np.isfinite(other):np.testing.assert_allclose(other,t,atol=1e-10)
        if h==(2,):np.testing.assert_allclose([t,s],quartic(x,y)[[0,2]],atol=1e-10)
        np.testing.assert_allclose([direct,np.mean(sym)],[t,s],atol=1e-10)
        rows.append(dict(k=k,n=n,p=p,h='.'.join(map(str,h)),orders=len(order),
           patterns=len(list(restricted(tuple(range(2*k))))),terms=len(plan(h)[1]),
           symmetric_terms=len(plan(h,'symmetric')[1]),full=t,sym=s,product=other,
           error=abs(t-direct),sym_error=abs(s-np.mean(sym))))
    return rows

def formula():
    r=np.random.default_rng(310043)
    for n in range(4,11):
        for p in (1,2,4):
            U=r.normal(size=(p,p))
            V=U@U.T
            z=np.zeros((n,p))
            t,R=all_orders(z,np.broadcast_to(U,(2*n,p,p)))
            assert np.count_nonzero(R[:3])==0
            for m in ['area','power','square']:
                a,b=target(n,m);c=coeff(n,a,b)
                def v(x):
                    d=np.array([a,b-x,x])
                    return d@R[-1]@d
                err=0
                for u in (-1,0,b/2,c,1,2):
                    g=variance(n,a,b,u,V)
                    np.testing.assert_allclose(g,v(u),atol=2e-9,rtol=2e-10)
                    err=max(err,abs(g-v(u))/(1+abs(g)))
                assert v(c)<=min(v(0),v(b/2))+1e-8
                yield dict(n=n,p=p,mode=m,weight=c,null=v(0),oracle=v(c),half=v(b/2),
                   ratio=v(c)/v(0)if p>1 else np.nan,error=err)
def nonnull():
    r=np.random.default_rng(83114)
    for n in (4,6,9):
        for mode in ['sphere','equal','different','cells','rank-one']:
            for sample in range(5):
                p=3
                Z=r.normal(size=(n,p))
                if sample==0:Z[1:]=0
                if sample==1:Z[:,1:]=0
                if sample==2:Z[:n//2]=Z[0]
                if sample==3:Z=Z*np.array([1,.1,.01])
                H=r.normal(size=(2*n,p,p))/np.sqrt(p)
                if mode=='sphere':H[:]=np.eye(p)
                if mode=='equal':H[:]=H[0].copy()
                if mode=='different':H[:n]=H[0].copy();H[n:]=H[-1].copy()
                if mode=='rank-one':H[:,:,1:]=0;H[:]=H[0].copy()
                t,R=all_orders(Z,H)
                np.testing.assert_allclose(t,estimate(Z,Z),atol=1e-10)
                q=np.array([0,-1.,1])
                # Both estimators agree through first order about any clean panel.
                assert np.max(np.abs(R[0]@q))<1e-9
                for m in ('area','power'):
                    a,b=target(n,m)
                    d=np.array([a,b,0.])
                    h=coeff(n,a,b)
                    for gain in [0,.2,1,5,20]:
                        M=sum(gain**(2*(3-j))*u for j,u in enumerate(R))
                        def v(k):return (d+k*q)@M@(d+k*q)
                        if v(0)<1e-13:continue
                        opt=-d@M@q/(q@M@q) if q@M@q>1e-12 else np.nan
                        yield dict(n=n,noises=mode,signal=sample,gain=gain,target=m,
                          original=v(0),corrected=v(h),half=v(b/2),relative=v(h)/v(0),
                          oracle=opt if np.isfinite(opt)else None,weight=h)
def paired_noise():
    r=np.random.default_rng(262002)
    for n in [4,8,32]:
        for mode in ('gaussian','skew'):
            p=5;L=r.standard_normal((p,p))/np.sqrt(p)
            a=[]
            for j in range(50):
                t=(2000,2,n,p)
                z=r.normal(size=t)if mode=='gaussian'else r.exponential(size=t)-1
                z=z@L.T
                x,y=z[:,0],z[:,1]
                d=estimate(x,y)
                if j==0:
                    shifts=r.normal(size=(2,1,p))
                    np.testing.assert_allclose(d,estimate(x+shifts[0],y+shifts[1]),atol=1e-10)
                a.append(d)
            d=np.concatenate(a)
            for m in ['area','power']:
                a,b=target(n,m);c=coeff(n,a,b)
                o=score(d,n,m,0);t=score(d,n,m)
                yield dict(n=n,law=mode,draws=len(d),target=m,
                    expected=variance(n,a,b,c,L@L.T)/variance(n,a,b,0,L@L.T),
                    ratio=t.var()/o.var(),estimate=t.mean(),se=t.std()/np.sqrt(len(t)))
def run():
    d=ROOT/'results/S311';d.mkdir(exist_ok=True)
    r=[(k,n,p)for k in range(1,4)for p in [1,3,5]for n in [2*k,2*k+1]]+[(4,8,3)]
    z=pd.DataFrame(sum((enumeration(*v)for v in r),[]))
    z.to_csv(d/'exact.csv',index=False)
    print('exact',len(z),z.error.max(),z.sym_error.max(),flush=True)
    a=pd.DataFrame(formula());a.to_csv(d/'null.csv',index=False)
    print('null',len(a),a.error.max(),flush=True)
    b=pd.DataFrame(nonnull());b.to_csv(d/'alternative.csv',index=False)
    f=b[b.gain>0]
    print(f.groupby(['noises','target']).relative.agg(['size','min','median','max']).round(6).to_string(),flush=True)
    c=pd.DataFrame(paired_noise());c.to_csv(d/'mc.csv',index=False)
    print(c.round(6).to_string(index=False),flush=True)
if __name__=='__main__':run()

