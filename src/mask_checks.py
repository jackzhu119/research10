"""S338. Signed orbit vs all key expansions, general masks and risk."""
from itertools import permutations,product
import numpy as np
from math import comb,factorial
import pandas as pd
from guard_linear import guard,project
from order_height_checks import masks,base_maps,direct
from forward_minor import basis
from forward_checks import designs,noise
from mask_minor import fit
from sequential_minor import compound
from measure_source import ROOT

def compare():
    tab=pd.read_csv(ROOT/'results/S336/direct.csv')
    maps={j:list(masks(j)) for j in [3,4]}
    rows=[]
    for v in tab.itertuples():
        n=v.n;D=designs(n)[v.design];K=maps[n][v.pattern]
        m=fit(K,v.k,D)
        ok=m is not None
        assert ok==v.coefficient_fit,(n,v.design,v.k,v.pattern,ok)
        rows.append(dict(n=n,pattern=v.pattern,design=v.design,k=v.k,covered=pd.notna(v.budget),
                         fit=ok,info=m.information if ok else np.nan))
    return pd.DataFrame(rows)

def arbitrary():
    rng=np.random.default_rng(23375)
    for i in range(64+48):
        if i<64:
            n=3;K=np.zeros((3,3),bool)
            K[~np.eye(3,dtype=bool)]=np.unpackbits(np.array([i],dtype='uint8'))[-6:]
        else:
            n=4;K=(rng.random((n,n))<rng.random())&~np.eye(n,dtype=bool)
        G,P=base_maps(K)
        for name in ['none','constant','line']:
            D=designs(n)[name]
            W=noise(n,.6)
            for k in range(1,n):
                x=fit(K,k,D,temporal=W)
                flag=x is not None
                yes,err=direct(G,P,D,k)
                assert yes==flag,(i,k,name)
                gap=np.nan
                if k==1 and flag:
                    gap=np.max(np.abs(x.A-project(K,W,D).G))
                    assert gap<1.e-8
                yield dict(n=n,pattern=i,design=name,k=k,fit=flag,full_residual=err,projection_gap=gap)
def from_forward():
    for n in [4,5,6]:
        for key,D in designs(n).items():
            for cor in (0.,.7):
                K=noise(n,cor);q=basis(n,D,K)
                for k in range(1,min(n,4)):
                    u=fit(guard(n,0),k,D,temporal=K)
                    assert (u is not None)==(q.capacity>=k)
                    if u:
                        z=compound(q.F(np.arange(n))@q.H,k)/q.rho(k)
                        gap=np.max(np.abs(z-u.A))
                        assert gap<1.e-7
                        yield dict(n=n,k=k,design=key,rho=cor,gap=gap)
def exact():
    rng=np.random.default_rng(97121)
    for n in [4,5,6]:
        Z=rng.normal(size=(n,4))
        T=Z-Z.mean(0)
        pi=np.array(list(permutations(range(n))))
        J=np.eye(n)[pi].swapaxes(-1,-2)
        past=guard(n,0);weird=past.copy();weird[0,2]=True
        sparse=(rng.random((n,n))<.23)&~np.eye(n,dtype=bool)
        for name,K in [('past',past),('sparse',sparse),('nontransitive',weird),('overlap',guard(n,1))]:
            W=rng.normal(size=(n,n))*K
            y=Z[pi]+np.sin(W@Z[pi])+rng.normal(size=(n,4))
            for shift in [0,1]:
                D=np.ones((n,shift))
                for k in [1,2,3]:
                    op=fit(K,k,D)
                    if op is None:continue
                    obs=compound(y,k);M=np.mean(obs@obs.swapaxes(-1,-2),axis=0)
                    if np.linalg.eigvalsh(M)[0]<=1.e-11:raise ValueError('moment rank')
                    oracle=fit(K,k,D,moment=M)
                    truth=compound(T,k);L=compound(J,k)
                    v=np.sum(truth**2)
                    def check(rule):
                        R=L@(rule.A@obs)
                        drift=y+D@rng.normal(size=(shift,4))
                        np.testing.assert_allclose(rule.A@compound(drift,k),rule.A@obs,atol=1.e-9)
                        np.testing.assert_allclose(R[0],rule(pi[0],y[0]),atol=1.e-9)
                        b=np.linalg.norm(R.mean(0)-truth)/np.sqrt(v)
                        risk=np.sum((R-truth)**2)/len(pi)
                        assert b<1.e-9
                        np.testing.assert_allclose(risk,np.trace(rule.A@M@rule.A.T)-v,rtol=1.e-9)
                        return b,risk/v
                    a,r=check(op);b,h=check(oracle)
                    assert h<=r+1.e-7
                    np.testing.assert_allclose(oracle.second/v-1,h,rtol=1.e-8)
                    yield dict(n=n,law=name,k=k,shift=shift,orders=len(pi),bias=max(a,b),
                               iid=r,oracle=h,reduction=1-h/r)
def run():
    dst=ROOT/'results/S338';dst.mkdir(exist_ok=True)
    a=compare();a.to_csv(dst/'reduction.csv',index=False)
    print('S336',len(a),a.groupby(['covered','k']).fit.agg(['size','sum']),flush=True)
    t=pd.DataFrame(arbitrary());t.to_csv(dst/'arbitrary.csv',index=False)
    print('arbitrary',len(t),t.fit.sum(),t.projection_gap.max(),flush=True)
    b=pd.DataFrame(from_forward());b.to_csv(dst/'forward.csv',index=False)
    print('forward',len(b),b.gap.max(),flush=True)
    c=pd.DataFrame(exact());c.to_csv(dst/'risk.csv',index=False)
    print('enumerated',len(c),c.bias.max(),c.groupby('k').reduction.agg(['min','median','max']),flush=True)
if __name__=='__main__':run()
