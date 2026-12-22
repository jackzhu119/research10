"""S197 exact-integral witnesses and finite checks independent of design outcomes."""
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from design_evidence import local
from design_finite import law,choices,crossing
from rank_evidence import midrank,two_cells,log_average

def poly(a):
    c=[F(1)]
    for x in a:
        c.append(F(0))
        for i in range(len(c)-1,0,-1):c[i]+=c[i-1]*x
    return sum(x/(i+1) for i,x in enumerate(c))

def toy(m,case):
    bank,k,p,pk=law(m)
    rows=[]
    for j,y in enumerate(bank):
        for x,q in choices(y,'parity' if case=='history' else case,1.):
            if case=='history':
                x=np.r_[0,np.cumsum(2*y[:-1]-1)]%3
            u=two_cells(y,x,m,full=True)
            h,d,a,r,lo,hi=local(y,2*u['rank']-1,m)
            grid=(h[:,None]-(np.arange(m+1)-a[:,None])/r[:,None])*d[:,None]
            for t,(l,b) in enumerate(zip(lo,hi),1):
                full=log_average(grid[:t,l:b+1].T)
                if abs(min(full)-u['minimum'][t-1])>2.e-12:raise ArithmeticError
            w=(m-y.cumsum()+y)/(2*m-np.arange(len(y)))
            z=2*midrank(x,np.zeros(len(x)))-1
            wrong=log_average(z*(y-w))
            rows.append(dict(k=k[j],mass=q*p[j],gain=u['minimum'][-1],naive=float(wrong),
                robust=np.exp(max(u['minimum'])),given=np.exp(max(u['fixed']))))
    df=pd.DataFrame(rows);null=case not in ['signal','wrong']
    np.testing.assert_allclose(df.mass.sum(),1)
    summary=dict(case=case,m=m,null=null,paths=len(df),
        mean=df.mass@np.exp(df.gain),log_mean=df.mass@df.gain,
        naive_mean=df.mass@np.exp(df.naive),naive_log=df.mass@df.naive)
    if case=='parity':np.testing.assert_array_equal(df.gain,0)
    cases=[]
    for val,g in df.groupby('k'):
        weights=g.mass.to_numpy()/pk[val]
        n=weights@np.exp(g.gain)
        max_r=crossing(g.robust.to_numpy(),weights)
        max_f=crossing(g.given.to_numpy(),weights)
        if null:
            if max(max_r,max_f)>1+1.e-10 or abs(n-1)>1.e-10:raise ArithmeticError
        cases.append(dict(case=case,m=m,k=val,null=null,mean=n,
                    max_crossing_robust=max_r,max_crossing_oracle=max_f))
    return summary,cases

def example():
    """Feasible binary midranks. Discrete mixing can have an interior minimum."""
    m=25;n=30
    j=np.arange(n);s=np.where(j%2==0,1,-1)
    y=(s<0).astype(int)
    x=s*np.where(j<22,-j,j)
    ranks=midrank(x,j%2)
    h,d,a,r,lo,hi=local(y,2*ranks-1,m)
    assert not h.any() and not a.any() and lo[-1]==0 and hi[-1]==10
    exact=[F(i//2,i//2+1)*(1 if i<22 else -1)/int(r[i]) for i in range(n)]
    np.testing.assert_allclose(-d/r,list(map(float,exact)),atol=1.e-12)
    cont=[];disc=[];table=[]
    for k in range(11):
        delta=[k*z for z in exact]
        v=poly(delta)
        q=(3*prod(1+w/8 for w in delta)+prod(1+w for w in delta))/4
        np.testing.assert_allclose(float(v),np.exp(log_average(-d*k/r)),atol=1.e-12)
        cont.append(v);disc.append(q)
        table.append(dict(k=k,continuous=float(v),discrete=float(q),inverse=float(1/v),
                          continuous_exact=str(v),discrete_exact=str(q)))
    assert all(1/u+1/w>=2/v for u,v,w in zip(cont,cont[1:],cont[2:]))
    assert min(cont[0],cont[-1])==min(cont)
    assert disc[9]==min(disc)<min(disc[0],disc[10])
    return table

def tables():
    """Each row and column has residual margin 2. Truncate the redundant edges."""
    rows=np.array([a for a in product(range(3),repeat=3) if sum(a)==2])
    c=np.array([a for a in product(rows,repeat=3) if np.all(np.sum(a,axis=0)==2)])
    v=ConvexHull(c[:,:-1,:-1].reshape(len(c),4)).vertices
    assert (len(c),len(v))==(21,6)
    return c,v

def multi(repeats=200):
    """Exact rational multiclass gains and means. Verify non-vertex values too."""
    rng=np.random.default_rng(197)
    c,v=tables();base=np.ones((3,3),int)-np.eye(3,dtype=int)
    out=[]
    for j in range(repeats):
        # Two labels per cell are observed. Margins 4,4,4 initially.
        order=rng.permutation(6);g=(order//2)
        y=np.stack([np.flatnonzero(row) for row in base]).ravel()[order]
        x=rng.integers(-3,4,(6,3))
        ranks=midrank(x,g)
        observed=np.zeros_like(base);gains=[]
        for i,(h,k) in enumerate(zip(g,y)):
            left=4-observed[h].sum()
            counts=base[h]+c[:,h,:]-observed[h]
            u=[F(float(z)) for z in ranks[i]]
            gains.append([u[k]-sum(int(t)*w for t,w in zip(a,u))/int(left) for a in counts])
            observed[h,k]+=1
        delta=list(zip(*gains))
        exact=[poly(a) for a in delta]
        fast=np.exp(log_average(np.array(delta,float)))
        diff=max(abs(fast-np.array(exact,float)))
        assert min(exact)==min(exact[k] for k in v) and diff<1.e-12
        a,b=rng.choice(len(c),2,replace=False)
        f=F(int(rng.integers(1,30)),31)
        mixed=poly([f*i+(1-f)*z for i,z in zip(delta[a],delta[b])])
        slack=f/exact[a]+(1-f)/exact[b]-1/mixed
        if slack<0:raise ArithmeticError
        out.append(dict(draw=j,points=len(c),vertices=len(v),minimum=float(min(exact)),
                        slack=float(slack),max_error=diff))
    return out

def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    tests=[];conds=[]
    for m in [2,3,4]:
        for case in ['parity','last_only','carry','history']+(['noise','signal','wrong'] if m<4 else []):
            summary,cond=toy(m,case)
            tests.append(summary);conds+=cond
    for name,rows in [('binary',tests),('null_by_count',conds),('mixture',example()),('vertices',multi())]:
        pd.DataFrame(rows).to_csv(dest/(name+'.csv'),index=False)
    print(pd.DataFrame(tests).round(6).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]))
