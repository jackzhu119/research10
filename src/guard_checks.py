"""S335. Check unrestricted assignment scores, block solve and actual risk."""
from itertools import permutations,product
import numpy as np
import pandas as pd
from scipy.linalg import null_space
from guard_linear import guard,visibility,project,gram,verify
from forward_minor import basis
from forward_checks import designs,noise
from sequential_minor import contrasts
from measure_source import ROOT

def flatten(k,D,M):
    n=len(k)
    # Use full n^2 variables. No row Schur formula in this solve.
    E=np.eye(n*n).reshape(-1,n,n)
    eq=np.c_[E.sum(1),E[:,k.T],(E@D).reshape(len(E),-1)]
    V=null_space(eq.T)
    x=V.T@np.eye(n).ravel()
    if np.linalg.norm(x)<1.e-9:return None
    C=V.T@np.kron(np.eye(n),M)@V
    v=V@np.linalg.solve(C,x)
    return v.reshape(n,n)*(n-1)/np.trace(v.reshape(n,n))

def independent_score(k,D,M):
    """Fit a least favorable mean for every contrast independently
    with nuisance keys and pathwise shifts. No assumed equivariance."""
    n=len(k);pi=np.array(list(permutations(range(n))))
    N=len(pi);P=np.eye(n)-1/n
    signal=P[pi]
    terms=[]
    for t in range(n):
        keys=pi[:,k[t]]
        if keys.size:
            _,code=np.unique(keys,axis=0,return_inverse=True)
            code=code.ravel()
        else:code=np.zeros(N,int)
        u=np.eye(code.max()+1)[code]
        terms.append(u[:,None,:]*np.eye(n)[None,:,t,None])
    terms.append(np.kron(np.eye(N),D).reshape(N,n,-1))
    A=np.concatenate(terms,axis=-1)
    W=np.linalg.inv(np.linalg.cholesky(M))
    x=np.linalg.lstsq((W@A).reshape(N*n,-1),(W@signal).reshape(N*n,-1),rcond=None)[0]
    residual=signal-A@x
    return pi,residual

def checks():
    rng=np.random.default_rng(85207)
    for n in [3,4,5,7,9]:
        a=np.arange(n)
        for tag,D in designs(n).items():
            ks=[guard(n,0),guard(n,1),guard(n,2),visibility(a+rng.integers(0,3,n))]
            ks.extend((rng.random((n,n))<p)&~np.eye(n,dtype=bool)for p in [.2,.5,.85])
            for pos,k in enumerate(ks):
                A=rng.normal(size=(n,n))
                M=np.eye(n)+A@A.T
                other=flatten(k,D,M)
                try:r=project(k,M,D)
                except ValueError as e:
                    if str(e)!='no nonzero trace':raise
                    assert other is None
                    r=None
                e0=e1=e2=np.nan
                if r:
                    e0=np.max(np.abs(r.G-other))
                    assert e0<1.e-8
                    np.testing.assert_allclose(r.second,np.sum((r.G@M)*r.G),rtol=1.e-9)
                    if pos==0:
                        q=basis(n,D,M)
                        e1=np.max(np.abs(q.F(a)@q.H/q.rho(1)-r.G))
                        assert e1<1.e-8
                if n<=4:
                    pi,target=independent_score(k,D,M)
                    R=r.G*r.information/(n-1)if r else np.zeros((n,n))
                    score=M@R.T@np.eye(n)[pi]
                    e2=np.max(np.abs(target-score))
                    assert e2<1.e-8
                yield dict(n=n,design=tag,pattern=pos,known=k.sum(),fit=r is not None,
                    projection_gap=e0,forward_gap=e1,full_score_gap=e2)

def all_laws():
    rng=np.random.default_rng(18492)
    n=6
    Z=rng.normal(size=(n,3));T=Z-Z.mean(0)
    orders=np.array(list(permutations(range(n))))
    # Fixed exogenous nonlinear effects and order-independent disturbances.
    for mode,k in [('past',guard(n,0)),('guard1',guard(n,1)),('guard2',guard(n,2)),
                ('variable',visibility(np.array([2,1,3,4,4,5]))),
                ('sparse',rng.random((n,n))<.35)]:
        np.fill_diagonal(k,False)
        W=rng.normal(size=(n,n))*k
        shock=rng.normal(size=Z.shape)
        direct=Z[orders]
        b=np.sin(W@direct)+.4*(W@direct)+shock
        Y=direct+b
        M=gram(Y);risk0=np.sum(T*T)
        for shift in [0,1]:
            D=np.ones((n,shift))
            def competitor(m):return project(k,m,D).G
            if flatten(k,D,M)is None:continue
            oracle=competitor(M)
            for method,G in [('oracle',oracle),('identity',competitor(np.eye(n))),
                   ('disturbance',competitor(gram(b))),('learned12',competitor(gram(Y[rng.choice(len(Y),12)]))),
                   ('learned60',competitor(gram(Y[rng.choice(len(Y),60)]))),('naive',np.eye(n)-1/n)]:
                u=(G@Y)[np.arange(len(Y))[:,None],orders.argsort(axis=1)]
                truth=np.mean(np.sum((u-T)**2,axis=(1,2)))
                bias=np.linalg.norm(u.mean(0)-T)/np.sqrt(risk0)
                energy=np.sum((G@M)*G)
                discrepancy=abs(truth-(energy-risk0))
                if method!='naive':
                    assert bias<1.e-10 and discrepancy<1.e-9
                    assert energy>=np.sum((oracle@M)*oracle)-1.e-8
                yield dict(law=mode,shift=shift,method=method,bias=bias,
                    risk=truth/risk0,second=energy/risk0,identity_gap=discrepancy,orders=len(Y))

def table():
    for n in (5,9,10,11,12,20,60,72,190,200):
        for h in [0,1,4]:
            for shift in (0,1):
                K=noise(n,.7)
                for tag,M in [('iid',np.eye(n)),('correlated',K)]:
                    a=dict(n=n,h=h,shift=shift,metric=tag)
                    try:q=project(guard(n,h),M,np.ones((n,shift)))
                    except ValueError as e:
                        if str(e)!='no nonzero trace':raise
                        assert n<=(h+1)*(1+shift)
                        yield dict(**a,fit=False)
                        continue
                    assert n>(h+1)*(1+shift)
                    yield dict(**a,fit=True,information=q.information,loss=q.second,
                          per_contrast=q.second/(n-1),iid=np.sum(q.G*q.G))
def run():
    dst=ROOT/'results/S335';dst.mkdir(exist_ok=True)
    q=pd.DataFrame(checks());q.to_csv(dst/'design.csv',index=False)
    print(len(q),'designs',q.fit.sum(),'feasible')
    print(q[['projection_gap','forward_gap','full_score_gap']].agg(['count','max']))
    t=pd.DataFrame(all_laws());t.to_csv(dst/'risk.csv',index=False)
    print(t.pivot(index=['law','shift'],columns='method',values='risk').round(4).to_string())
    print(t.query('method!="naive"')[['bias','identity_gap']].max())
    b=pd.DataFrame(table());b.to_csv(dst/'cost.csv',index=False)
    print(b[(b.metric=='iid')&(b['shift']==1)&(b.h==4)].round(4).to_string(index=False))
if __name__=='__main__':run()
