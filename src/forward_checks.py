"""S334. Independent checks by expansion, least norm and exact permutations."""
from itertools import permutations,combinations,product
from math import factorial,comb
import numpy as np
import pandas as pd
from forward_minor import basis,elementary,compound
from sequential_minor import contrasts
from measure_source import ROOT

def designs(n):
    v=np.linspace(-1,1,n)
    return {'none':np.empty((n,0)),'constant':np.ones((n,1)),
          'line':np.c_[np.ones(n),v], 'level':np.c_[np.ones(n),v>=0],
          'terminal':np.c_[np.ones(n),v==1],'duplicate':np.c_[v,v,2*v]}
def noise(n,rho):
    return rho**np.abs(np.arange(n)[:,None]-np.arange(n)[None,:])
def exact(n,D,K,name):
    rng=np.random.default_rng(16191+n);Z=rng.normal(size=(n,4))
    q=basis(n,D,K);kmax=min(4,q.capacity)
    pi=np.array(list(permutations(range(n))))
    z=Z[pi]
    # Arbitrary nonlinear dependence on previous draws and fixed disturbances.
    a=rng.normal(size=Z.shape)+np.sin((np.cumsum(z,1)-z)*2.4)
    a[:,1:]+=z[:,:-1]**3/3
    raw=z+a
    V=np.stack([q.F(o)for o in pi]);X=V@(q.H@raw)
    m=np.stack([q.least_favorable(o,Z)for o in pi])
    np.testing.assert_allclose(q.H@m,V.transpose(0,2,1)@Z,rtol=1.e-10,atol=2.e-10)
    np.testing.assert_allclose(V.transpose(0,2,1)@V,np.broadcast_to(np.diag(q.d),(len(V),len(q.d),len(q.d))),atol=2.e-11)
    drift=D@rng.normal(size=(D.shape[1],4))
    np.testing.assert_allclose(V@(q.H@(raw+drift)),X,atol=2.e-10)
    P=np.eye(n)-1./n
    alt=V@(q.H@(raw+np.roll(z,-1,axis=1)))
    interact=V@(q.H@(raw+z*np.cos(z.cumsum(1)-z)))
    for k in range(1,kmax+1):
        t=compound(P@Z,k)
        def bias(x):return np.linalg.norm(compound(x,k).mean(0)/q.rho(k)-t)/np.linalg.norm(t)
        score=compound(V@V.transpose(0,2,1),k).mean(0)
        err=np.max(np.abs(score/q.rho(k)-compound(P,k)))
        b=bias(X);assert max(b,err)<1.e-10
        yield dict(n=n,design=name,K01=K[0,1],capacity=q.capacity,k=k,orders=len(pi),
                   rho=q.rho(k),relative_error=b,projection_error=err,future=bias(alt),
                   interaction=bias(interact))

def all_coefficients(n,D,K,k,method):
    """Solve without the formula. Unknowns are coefficients of ALL observed
    minors in a whitened D-invariant basis at every permutation. Each past
    prefix has its own free additive nuisance row. Enforce equality of all
    formal k-wedge coefficients, including nuisance terms."""
    pi=np.array(list(permutations(range(n))));N=len(pi)
    pref={o[:t] for o in map(tuple,pi)for t in range(n)}
    nodes={p:j+n for j,p in enumerate(sorted(pref))}
    d=len(pref)+n
    G=np.zeros((N,n,d))
    for l,o in enumerate(map(tuple,pi)):
        for j,i in enumerate(o):G[l,j,[i,nodes[o[:j]]]]=1.
    # Obtain an unrelated (non-forward) quotient basis from one SVD.
    from scipy.linalg import null_space
    H=null_space(D.T).T
    H=np.linalg.solve(np.linalg.cholesky(H@K@H.T),H)
    P=np.eye(n)-1/n
    h=len(H)
    target=compound(np.pad(P,((0,0),(0,d-n))),k)
    if k<=h:
        A=compound(H@G,k).reshape(N*comb(h,k),-1)/N
        x,_,r,_=np.linalg.lstsq(A.T,target.T,rcond=None)
        err=np.linalg.norm(A.T@x-target.T)/np.linalg.norm(target)
    else:r=0;err=1.
    q=basis(n,D,K)
    fit=bool(err<1.e-8)
    assert fit==(k<=q.capacity)
    gap=np.nan;bound=np.nan;variance=np.nan
    if fit:
        weights=np.stack([compound(q.F(o)@q.H@K@H.T,k)/q.rho(k)for o in pi])
        manual=weights.transpose(0,2,1).reshape(x.shape)
        gap=np.max(np.abs(x-manual))
        variance=factorial(k)*np.sum(x*x)/N
        bound=factorial(k)*comb(n-1,k)/q.rho(k)
        assert gap<1.e-8 and abs(variance-bound)<1.e-7
    return dict(n=n,k=k,design=method,K01=K[0,1],dimension=d,unknown=N*comb(h,k),
             rank=r,feasible=fit,residual=err,max_difference=gap,total_variance=variance,bound=bound)

def finite(n,D,K):
    """Non-Gaussian null with correlated temporal and feature axes."""
    q=basis(n,D,K)
    L=np.linalg.cholesky(K);M=np.array([[1.,0],[.4,1.2]]);S=M@M.T
    signs=np.array(list(product([-1.,1.],repeat=2*n))).reshape(-1,n,2)
    noise=L@signs@M.T
    P=np.eye(n)-1/n
    pi=np.array(list(permutations(range(n))))
    X=np.stack([q.F(o)@q.H for o in pi])[:,None]@noise
    for k in range(1,min(q.capacity,2)+1):
        y=compound(X.reshape(-1,n,2),k).reshape(len(pi)*len(signs),-1)/q.rho(k)
        obs=y.T@y/len(y)
        theory=np.kron(compound(P,k),compound(S,k))*factorial(k)/q.rho(k)
        e=np.max(np.abs(theory-obs))
        assert e<1.e-9
        yield dict(n=n,drift=D.shape[1],K01=K[0,1],order=k,points=len(y),
                   max_covariance_error=e,observed=np.trace(obs),predicted=np.trace(theory))

def rules(n,constant,K):
    I=np.eye(n);p=np.arange(n);start=int(constant)
    U=contrasts(p,start=start)*(n-1)/(n-1-start)
    if constant:
        yield 'anchor',U@(I[1:-1]-I[0])
        yield 'past_mean',U@(I[1:-1]-np.cumsum(I,0)[:-2]/np.arange(1,n-1)[:,None])
    else:yield 'ordinary_sequential',U@I[:-1]
    for name,C in [('identity',None),('specified',K)]:
        q=basis(n,np.ones((n,start)),C)
        yield name,q.F(p)@q.H/q.rho(1)
def limits():
    """Null precision and a direct-effect counterexample. Same matrix risk
    per feature, pure unit-scale noise or pure signal averaged over orders."""
    for n in [5,10,60,190]:
        P=np.eye(n)-1/n
        for c in [False,True]:
            for cor in [0.,.8,-.6]:
                K=noise(n,cor)
                for model,G in rules(n,c,K):
                    np.testing.assert_allclose(np.trace(G),n-1,atol=1.e-11)
                    if c:np.testing.assert_allclose(G.sum(1),0,atol=1.e-10)
                    # Uniform label permutations isotropize the centered space.
                    # Signal risk divided by true centered energy.
                    gain=np.sum(((G-P)@P)**2)/(n-1)
                    yield dict(n=n,constant=c,true=cor,model=model,
                             null=np.trace(G@K@G.T),iid=np.sum(G*G),signal=gain,
                             innovation=.8**2*np.sum(G*G)+gain)
def run():
    d=ROOT/'results/S334';d.mkdir(exist_ok=True)
    a=pd.DataFrame(row for n in [4,5,6]for key,D in designs(n).items()
                   for rho in [0.,.75]for row in exact(n,D,noise(n,rho),key))
    a.to_csv(d/'permutations.csv',index=False)
    print(len(a),'permutation tests',a.relative_error.max(),'projection',a.projection_error.max(),
          'future/interaction median',a.future.median(),a.interaction.median())
    b=pd.DataFrame(all_coefficients(4,D,noise(4,rho),k,key)for key,D in designs(4).items()
                   for rho in [0.,.6]for k in [1,2,3])
    b.to_csv(d/'direct.csv',index=False)
    print(len(b),'direct',b.feasible.sum(),'feasible, max difference',b.max_difference.max())
    c=pd.DataFrame(row for D in list(designs(4).values())[:3]for rho in [0.,.7]
                   for row in finite(4,D,noise(4,rho)))
    c.to_csv(d/'finite.csv',index=False)
    print(len(c),'finite laws',c.max_covariance_error.max())
    f=pd.DataFrame(limits());f.to_csv(d/'cost.csv',index=False)
    print(f[(f.n==10)&(f.true!=-.6)].round(5).to_string(index=False))
if __name__=='__main__':run()
