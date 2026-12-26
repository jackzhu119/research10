"""Exact and numerical checks on sample weights and the isotropic correction.

For Z a T by K doubly centered panel, take iid additive N(0,v) cell
errors before centering. After centering their covariance is v P_T x
P_K. Denote U=sum Z^3, L=tr(P Hessian)/2. Write T^2 F=QU+<H,C>-2V,
with Q=sum Z^2, H=Z'Z, C=(Z.^2)'Z, V=diag(H)'C'1. Then
 L(QU)=((T-1)(K-1)+6) U,
 L(<H,C>)=(T-1+K+2) U, L(V)=4 U.
To see this L(H)=(T-1)P_K, L(C)=0 (column sums vanish), L(U)=0.
For <H,C> the cross gradient at a row z contributes
 sum_ij (2 z_j^2 z_i P_ii + 3 z_j z_i^2 P_ij + z_i^3 P_jj)
 = (K+2) sum z_i^3. For V it gives
 sum_ij (4 z_j^2 z_i P_ij + 2 z_j z_i^2 P_jj) = 4 sum z_i^3.
Thus L(F)=K U/T and higher contractions vanish. The noisy expectation
is F+v K cubic. With n iid Gaussian views and their mean use v/n.
An independent estimate of v is provided by the pooled sum of squared
centered residuals divided by (n-1)(T-1)(K-1). Identical covariance
is not enough for independence of Gaussian sample mean and residuals
if the views themselves are correlated without suitable structure.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from math import factorial,prod
from harmonic_views import moments,norms,distinct,lattice,simple,count
from gain_orientation import residual,cubic,fifth
out=Path(__file__).resolve().parents[1]/'results/S299'

def iso(views):
    n,t,k=views.shape[-3:]
    if n<2 or min(t,k)<2:raise ValueError('dimensions')
    mu=views.mean(-3)
    var=((views-mu[...,None,:,:])**2).sum((-3,-2,-1))/((n-1)*(t-1)*(k-1))
    return fifth(mu)-(k/n)*var*cubic(mu)

def trace_check():
    rng=np.random.default_rng(299)
    rows=[]
    for t,k in [(2,3),(3,3),(4,5),(9,4),(4,9),(15,6),(6,15),(12,12)]:
        basis=residual(np.eye(t*k).reshape(t*k,t,k))
        exact=[]
        for _ in range(30):
            x=residual(rng.normal(size=(t,k)))
            a,b=[fifth(x+i*basis)+fifth(x-i*basis)-2*fifth(x)for i in [1,2]]
            exact.append((abs(cubic(x)*k-(16*a-b).sum()/24),abs((b-4*a).sum()/24)))
        rows.append(dict(T=t,K=k,n=len(exact),second=max(x[0]for x in exact),fourth=max(x[1]for x in exact)))
    z=pd.DataFrame(rows)
    assert z.second.max()<1.e-9 and z.fourth.max()<1.e-9
    z.to_csv(out/'trace.csv',index=False)
    return z

def symbolic():
    import sympy as s
    n,t,u=s.symbols('n t u')
    D=(n-2)*(n-3);G=n**3+11*n*n+30*n+40
    # Scale A to 1
    t0=2*(n*n+9*n+12)/(n*G);u0=-16*(n+6)/(n*n*G)
    R=(n+4)*(n+8)*u**2/(n-2)+10*(n+6)*(t+2*u)**2/D
    V=R+(1-20*t-24*u)**2/D/(n-4)
    for x in (t,u):assert s.factor(V.diff(x).subs({t:t0,u:u0}))==0
    assert s.factor(2/(n*n+n+4)-t0-2*(n-3)*(n+4)**2/((n*n+n+4)*n*G))==0
    assert s.factor(R.subs({u:(1-20*t)/24,n:4}).diff(t).subs(t,t0.subs(n,4)))==0
    assert (1-20*t0-24*u0).subs(n,4)==0

def check_norms():
    rows=[];coeffs=[]
    for d in [3,5]:
        for n in range((d+1)//2,101):
            M=moments(n,d)
            a=norms(n,M)
            b=norms(n,distinct(n,d))if n>=d else {}
            for j in range(1,d+1):
                if b:assert a[j]==b[j]if j<3 else a[j]<b[j]
                rows.append(dict(degree=d,n=n,component=j,harmonic=float(a[j]),
                    distinct=float(b[j])if b else np.nan,ratio=float(a[j]/b[j])if b else np.nan,
                    scalar_null=factorial(j)*float(a[j])if j==d else np.nan))
            if n<=15:
                for z,u in lattice(n,d,M).items():
                    coeffs.append(dict(degree=d,n=n,numerator=' '.join(map(str,z)),denominator=d,
                         terms=count(n,z),coefficient=str(u)))
                assert sum(count(n,z)*u for z,u in lattice(n,d,M).items())==1
    pd.DataFrame(coeffs).to_csv(out/'lattice.csv',index=False)
    x=pd.DataFrame(rows)
    x.to_csv(out/'variance.csv',index=False)
    print(x.query('degree==5 and n in [3,4,5,8,15] and component>=3').round(6).to_string(index=False))
    return x

if __name__=='__main__':
    out.mkdir(exist_ok=True)
    symbolic();check_norms();print(trace_check().to_string(index=False))
