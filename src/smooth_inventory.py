"""S361. Logarithmic loss for a fixed finite inventory and smooth local reward.

Let f be finite continuous concave on the closed K-simplex, C^4 in its
relative interior with negative definite Hessian along its tangent
throughout the interior. K fixed, initial composition p=x/n in a fixed
compact interior region. Each conditional assignment distribution q
earns f(q), with exact total counts x and no other restrictions.
Set S(p)=diag(p)-pp', a(p)=-trace(f''(p) S(p))/2. The choice of smooth
local extension off the simplex is immaterial. For the uniform multiset
permutation U AND the optimal adaptive law V,
        value = n f(p) - a(p) log n + O(1).
The bound is uniform in the indicated initial compositions. This is
a special finite-inventory result. The general pattern of a common
logarithmic correction and bounded dynamic-policy gap has precedent in
Chen & Zhang DOI 10.2139/ssrn.7515319. For K=2, maximizing 4q(1-q)
is also sequential selection of iid uniform marks under exact quota:
a threshold taking the top q fraction earns q-q^2/2. Multiply by 8
and subtract 4q, whose sum is fixed in expectation. See also Bray
10.1287/opre.2022.0036. No novelty assertion on the asymptotic form.

Uniform lower bound. At m remaining the composition P is a uniform
sample of m without replacement, with E P=p and covariance
  (n-m)/(m(n-1)) S(p).
Hypergeometric concentration by the bounded sampling inequality gives
Pr(||P-p||>z) <= 2 K exp(-2m z^2/K) by an adjacent coordinate union
bound. Thus E||P-p||^3=O(m^-3/2). Taylor expand in a fixed interior
neighborhood of the initial compact set. Outside, f and the Taylor
polynomial are bounded and the tail is exponentially small. Summing
over m gives n f(p)-a(p) n(H_n-1)/(n-1) + O(1) as asserted.

Upper bound. Take a smooth cutoff supported strictly inside the simplex,
one on the initial compact set, 0<=cutoff<=1. Write b=a times cutoff,
extended by zero. With m slots left and proportions y, use candidate
       F_m(y)=m f(y)-b(y) log m.
For a feasible next law q let Y_i=y+(y-e_i)/(m-1). The fluid part of
the Bellman slack equals
       D(q,y)+(m-1) sum q_i D(Y_i,y),
D(x,y)=f(y)+grad f(y)'(x-y)-f(x).
If y is outside the cutoff support the slack including the log term
is nonnegative by Jensen and b>=0, even at the boundary. Otherwise,
for large m, all Y_i are in a fixed interior set. Uniformly,
       D(q,y)>=c||q-y||^2
for all q (integrate curvature on an initial fixed fraction of the
segment). The second term is
       a(y)/m + O(||q-y||/m + 1/m^2).
Taylor expansion of b gives the remaining slack
       -b(y)/m + O(log(m)*(||q-y||/m+1/m^2)).
Because a>=b, completing the square leaves slack at least
       c||q-y||^2/2 - C*(1+log(m)^2)/m^2.
Bound the finite set of small m separately. The residual is summable,
so telescoping controls ANY assignment rule and proves the bound.
It also bounds total expected squared deviation from the inventory law
when visiting a fixed interior compact set for every O(1)-optimal policy.
It does not force exact equality or a universal numerical constant.

Harmonic utility 1/sum(w_i^2/p_i), strictly positive fixed w summing
to one, is zero on incomplete support, C^infinity on the interior.
Its curvature is negative definite on the tangent by strict weighted
Cauchy-Schwarz (only radial directions give equality). Entropy uses
natural logarithms and is maximized exactly by the uniform schedule.
The theorem is not uniform over K or sparse boundary compositions:
with n distinct labels harmonic information is 1 at the first draw
and 0 forever after. Nonsmooth objectives are tested separately.
"""
import numpy as np
import pandas as pd
from math import lgamma,log
from itertools import combinations_with_replacement
from measure_source import ROOT
from quota_information import inventory_solver,binary_inventory

def harmonic(p,w):
    p=np.asarray(p,float);w=np.asarray(w,float)
    f=1./np.sum(w*w/p)
    v=(w/p)**2
    H=2*f**3*np.outer(v,v)-2*f**2*np.diag(v/p)
    a=f*f*v.sum()-f**3*np.sum(w**4/p**3)
    return f,a,H
def vector_step(v,w):
    a=v.max(1);d=a[:,None]-v
    lo=np.zeros(len(a));hi=np.ones(len(a))
    for _ in range(48):
        x=(lo+hi)*.5
        side=np.sqrt(d+x[:,None])@w<1.
        lo=np.where(side,x,lo);hi=np.where(side,hi,x)
    return a+lo
def multitable(k,m,w):
    # Symmetry quotient only when w is uniform. Otherwise use all counts.
    w=np.asarray(w,float)
    opt=np.zeros((m+1,)*k);u=np.zeros_like(opt)
    if np.all(w==w[0]):
        choices=np.array(list(combinations_with_replacement(range(1,m+1),k)))
        symmetric=True
    else:
        choices=np.indices((m,)*k).reshape(k,-1).T+1;symmetric=False
    seq=choices.sum(1).argsort()
    for x in np.split(choices[seq],np.flatnonzero(np.diff(choices[seq].sum(1)))+1):
        y=x[:,None,:]-np.eye(k,dtype=int)
        if symmetric:y.sort(axis=2)
        idx=tuple(y.transpose(2,0,1))
        s=tuple(x.T)
        opt[s]=vector_step(opt[idx],w)
        p=x/x.sum(1,keepdims=True)
        u[s]=np.sum(p*u[idx],axis=1)+1./np.sum(w*w/p,axis=1)
    return opt,u
def row(x,w,a,b,label):
    p=np.array(x)/sum(x);k=len(x);n=sum(x)
    if label=='entropy':
        f=-p@np.log(p);curv=(k-1)/2
    elif label=='harmonic':f,curv,_=harmonic(p,w)
    else:raise ValueError(label)
    return dict(utility=label,classes=k,n=n,counts='-'.join(map(str,x)),
        weight='-'.join(f'{s:.4g}'for s in w),optimum=a,uniform=b,
        fluid=n*f,coefficient=curv,log_correction=curv*log(n),gain=a-b,
        optimal_residual=n*f-a-curv*log(n),uniform_residual=n*f-b-curv*log(n))
def checks():
    gen=np.random.default_rng(9361)
    for k in range(2,9):
        for i in range(50):
            p=gen.dirichlet(np.full(k,3.))
            w=gen.dirichlet(np.full(k,2.))
            f,c,H=harmonic(p,w);S=np.diag(p)-np.outer(p,p)
            err=abs(c+np.trace(S@H)/2)
            assert c>0 and err<1.e-8
            v=gen.normal(size=k);v-=v.mean()
            h=1.e-5*min(p)/max(abs(v))
            def grad(y):
                q=1/((w*w/y).sum());return q*q*(w/y)**2
            check=np.linalg.norm((grad(p+h*v)-grad(p-h*v))/(2*h)-H@v)/max(np.linalg.norm(H@v),1.e-9)
            assert v@H@v<0 and check<1.e-5
            yield dict(k=k,case=i,error=err,gradient_error=check)
def run():
    out=ROOT/'results/S361';out.mkdir(exist_ok=True)
    c=pd.DataFrame(checks());c.to_csv(out/'curvature.csv',index=False)
    rows=[]
    for n,a,b,p in binary_inventory(8192):
        if n>=4 and n&(n-1)==0:
            for i in [n//2,n//4]:
                rows.append(row([i,n-i],[.5,.5],a[i],b[i],'harmonic'))
    for k,m,w in [(3,120,[1/3]*3),(4,48,[.25]*4),(3,40,[.5,.25,.25])]:
        a,b=multitable(k,m,w)
        if max(w)==min(w):
            solver=inventory_solver()
            for i in range(1,7):
                x=tuple(range(i,i+k));r=solver(x)
                np.testing.assert_allclose([a[x],b[x]],[r['optimum'],r['uniform']],atol=1.e-9)
        for i in sorted({1,2,4,8,16,32,m//2,m}):
            if i>m:continue
            for x in [tuple([i]*k),tuple([max(1,i//2)]*(k-1)+[i])]:
                assert a[x]>=b[x]-1.e-8
                rows.append(row(x,w,a[x],b[x],'harmonic'))
                q=lgamma(sum(x)+1)-sum(lgamma(j+1)for j in x)
                rows.append(row(x,w,q,q,'entropy'))
    r=pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)
    r.to_csv(out/'smooth.csv',index=False)
    print('curvature',len(c),c.error.max(),c.gradient_error.max())
    print(r.sort_values('n').groupby(['utility','weight']).tail(1)[['utility','weight','counts','coefficient','gain','optimal_residual','uniform_residual']].round(5).to_string(index=False))
if __name__=='__main__':run()
