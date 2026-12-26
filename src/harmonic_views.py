"""S299. An unbiased degree-five rule with a Gaussian variance comparison.

Notation: M_k is the symmetric tensor of moments of the input weights
w_i of k factors of f, under signed integration with sum(w)=1 and
total mass one. Thus summing one index of M_k gives M_{k-1}. Let
M_{311} denote an entry of M_5 with index multiplicities 3,1,1.
We average over permutations of the n observation indices. Unbiasedness
under separate sign changes requires M_2=M_4=M_22=0 (here single 2
and 4 denote entries, not tensor orders). Impose trace-free M_5, i.e.
sum_i M_{iiabc}=0 for every fixed a,b,c. Lower moments also have
zero trace by contraction. This additional restriction avoids Gaussian
noise contractions, not needed for unbiasedness.

Set A=1/(n(n-1)), t=M_21, u=M_41. The entries below follow by summation,
in particular M_32=u follows from the trace constraint with a=b=c.
For n>=5 these are all constraints with t,u free. Dividing the squared
Frobenius norms B_k by n(n-1) gives
 k=3: (n+2)t^2 + (A-2t)^2/(n-2)
 k=4: 4t^2+24t^2/(n-2)+(A-8t)^2/((n-2)(n-3))
 k=5: (n+4)(n+8)u^2/(n-2) + 10(n+6)(t+2u)^2/D
                    + (A-20t-24u)^2/(D(n-4)), D=(n-2)(n-3).
For k<=2 no choice. Minimize the last positive definite form,
obtaining t,u in moments(). For n=4 set the last numerator to zero
and omit that term. For n=3 also t=A/8, u=-t/2. The formulas extend
to those cases. The distinct-index U estimator has t=u=0 when n>=5.
The minimizers in t for k=3,4 are 2A/n^2 and 2A/(n^2+n+4) respectively.
The latter exceeds the k=5 choice by
  2A(n-3)(n+4)^2 / ((n^2+n+4)n(n^3+11n^2+30n+40)).
Thus the k=5 rule strictly decreases B_3,B_4,B_5 relative to U,
leaving B_1,B_2 unchanged. For cubics choose just the k=3 minimizer
(with n=2 forced t=A/2).

Why these norms matter: for iid Gaussian vector errors with any
covariance Sigma, Taylor expand f at the centre z. Each order k has
coefficient tensor M_k times D^k f(z)/k!. In a product of two orders,
any Gaussian pairing within the same factor vanishes by trace. Only
equal orders pair and there are k! bijections. Thus
   Var = sum_{k=1}^d B_k <D^k f, Sigma^{tensor k} D^k f>/k!.
This proves dominance in variance for every polynomial of degree <=5
against the all-distinct rule, strict if some improved term is nonzero.
No claim of UMVU in a larger class, sign superiority, or dominance for
non-Gaussian or different covariances. All degrees <=5 use one grid.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import factorial,prod,comb
from collections import Counter
import itertools as it
import numpy as np
from symmetric_views import partitions,expanded

def moments(n,d=5):
    if d not in (3,5)or not isinstance(n,int)or n<(d+1)//2:raise ValueError('n,d')
    A=Q(1,n*(n-1))
    c=n**3+11*n*n+30*n+40
    t=2*A*(n*n+9*n+12)/(n*c)if d==5 else 2*A/(n*n)
    u=-16*A*(n+6)/(n*n*c)
    q={'':Q(1),'1':Q(1,n),'2':Q(0),'11':A,'3':-(n-1)*t,'21':t}
    if n>2:q.update({'111':(A-2*t)/(n-2)})
    if d==3:return q
    q.update({'4':Q(0),'31':-t,'22':Q(0),'211':2*t/(n-2),
              '5':-(n-1)*u,'41':u,'32':u,'311':(-t-2*u)/(n-2),'221':-2*u/(n-2)})
    if n>3:
        D=(n-2)*(n-3)
        q.update({'1111':(A-8*t)/D,'2111':(3*t+6*u)/D})
        if n>4:q.update({'11111':(A-20*t-24*u)/D/(n-4)})
    return q

def count(n,z):
    r=len(z)
    return prod(range(n-r+1,n+1))//prod(factorial(i)for i in Counter(z).values())

def norms(n,entries):
    b={}
    for z,v in entries.items():
        k=sum(map(int,z))
        size=count(n,z)*(factorial(k)//prod(factorial(int(i))for i in z))
        b[k]=b.get(k,0)+size*v*v
    return b

def key(z):return ''.join(str(i)for i in sorted(z,reverse=True)if i>0)

def distinct(n,d):
    if d>n:raise ValueError('insufficient views')
    return {key(a):Q(int(max(a)<=1),prod(range(n-j+1,n+1)))
            for j in range(d+1)for a in partitions(j,n)}

def subsample(n,r,source):
    """Embed a symmetric r-view rule by averaging over all r-subsets."""
    if r>n:raise ValueError('subsample')
    return {key(a):source.get(key(a),0)*Q(comb(n-len(key(a)),r-len(key(a))),comb(n,r))
            if len(key(a))<=r else Q(0)
            for d in range(max(sum(map(int,z))for z in source)+1)for a in partitions(d,n)}

def simple(r=3,d=5):
    g=expanded(r,d)
    return {key(a):sum(u*prod(wi**ai for wi,ai in zip(w,a))for w,u in g)
            for j in range(d+1)for a in partitions(j,r)}

def assignments(n,a):
    # Orbit by arranging only the occupied slots (length <=5).
    z=tuple(i for i in a if i)
    for idx in it.combinations(range(n),len(z)):
        for v in sorted(set(it.permutations(z))):
            w=[0]*n
            for j,b in zip(idx,v):w[j]=b
            yield tuple(w)

def orbit_moment(n,z,a):
    """Integer sum of monomials w^a over orbit of z, without large grids."""
    r=len(a)
    if len(z)<r:return 0
    total=0
    for v in set(it.permutations(z,r)):
        rest=list(z)
        for i in v:rest.remove(i)
        total+=count(n-r,rest)*prod(i**j for i,j in zip(v,a))
    return total

@lru_cache(None)
def representation(n,d):
    # Degree d on sum w=1: match the top moments. Lower orders follow.
    from sympy import Matrix
    nodes=tuple(tuple(i for i in a if i)for a in partitions(d,n))
    V=Matrix([[orbit_moment(n,z,a)for z in nodes]for a in nodes])
    return nodes,V.inv()*d**d

def lattice(n,d,entries):
    from sympy import Matrix
    nodes,B=representation(n,d)
    x=B@Matrix([entries[key(a)]for a in nodes])
    return {a:Q(int(t.p),int(t.q))for a,t in zip(nodes,x)if t}

def compiled(n,d,rules):
    """Compile multiple numerator rules into shared polynomial evaluations."""
    w=[lattice(n,d,s)for s in rules]
    nodes=sorted(set().union(*w))
    args=[];values=[]
    for z in nodes:
        v=[float(k.get(z,0))for k in w]
        for a in assignments(n,z):
            args.append(a);values.append(v)
    return np.array(args,float)/d,np.array(values,float)

def ensemble(x,fn,plan,block=12):
    """x has shape (...,n,T,K), fn acts on last two axes."""
    W,C=plan
    y=np.asarray(x,float)
    if y.shape[-3]!=W.shape[1]:raise ValueError('inconsistent n')
    shape=y.shape[:-3];t,k=y.shape[-2:]
    xx=y.reshape(-1,W.shape[1],t*k)
    res=np.zeros((len(xx),C.shape[1]))
    for i in range(0,len(W),block):
        a=W[i:i+block]
        b=fn((a@xx).reshape(len(xx),len(a),t,k))
        res+=b@C[i:i+block]
    return res.reshape(shape+(C.shape[1],))
