"""S362. Any alphabet, any quotas, at most 0.600 extra Gini information.

NORMALIZATION. q is the conditional assignment law given all history.
Fix total counts and nominal alphabet K >= 2. u(q)=c(1-sum q_i^2),
c=K/(K-1), ranges from zero to one. Equivalently it is the normalized
conditional risk of the best squared-error label predictor. For K=2
this is 4p(1-p), also S360 binary information. It is not the harmonic
criterion for K>2. The comparator is the uniform permutation of the
fixed multiset, with no other constraints. No outcome assumptions.

Let m slots remain with proportions p, and let H_m be harmonic. Under
uniform shuffling the value is U_m(p)=A_m u(p), where A_1=0 and
A_m=m(m-H_m)/(m-1). Indeed the expected remaining Gini score at r
slots is u(p)*m(r-1)/(r(m-1)), by the probability two random remaining
labels differ. Sum over r.

EXACT PERFORMANCE DIFFERENCE. Let k be the current number of nonempty
labels, z=p-uniform_on_these_k and gamma=1-m A_(m-1)/(m-1)^2.
Expansion around q=p gives for m>=2
 u(q) + sum q_i U_(m-1)((mp-e_i)/(m-1)) - U_m(p)
   = c (gamma^2 ||z||^2 - ||q-p+gamma z||^2).
Only feasible i enter. Sum in conditional expectation: the continuation
terms telescope, so this is an exact accounting of the improvement of
ANY history-dependent schedule over uniform shuffling. At m=2 either
k=1 or p is uniform. At m>=3 and k>=2, subtract one occurrence of
every occupied label to get
 ||z||^2 <= (1-1/k)(1-k/m)^2.
Since c(1-1/k)<=1, improvement is at most the sum for m>=3 of
 b_m = (H_(m-1)/(m-1) - 2/m)^2.
This also controls deviation of any better policy: its total expected
c times squared distance from remaining proportions is at most
(sqrt(B)+sqrt(B-gain))^2 by the norm triangle inequality, B=sum b_m.

The series is <.600 by rational bounding below, independent of horizon,
alphabet size and imbalance. Proof of the tail after m=N: writing j=m-1,
H_j<=H_N+log(j/N), 2j/(j+1)>=2N/(N+1). Put C=upper_H_N-2N/(N+1).
For C>=1 the envelope (C+log(j/N))^2/j^2 is decreasing, so use its
value at N plus the integral N..infinity. This gives C^2/N^2 +
(C^2+2C+2)/N. For a certified binary maximum through N the same tail
works because all remaining states at N have that maximum as bound.

BINARY LIMIT. V_n(k) optimal at k copies of the first class. The slope
transform P_n(k)=(4-V_n(k)+V_n(k-1))/8 for k=1..n, extended by 0 and
1 at 0 and n+1, gives the next action probability with n+1 remaining.
The Bellman update gives
  P_n(k) = P_(n-1)(k) + (P_(n-1)(k-1)^2-P_(n-1)(k)^2)/2 .
This follows by induction because the right side is increasing in both
inputs on [0,1], stays in [0,1], and thus never needs clipping. It obeys
 k/(n+1+t_n) <= P_n(k) <= (k+t_n)/(n+1+t_n), t_n=H_n-1 (n>=1).
Base n=1 is exact. By symmetry it suffices to prove the upper bound.
Substitute both upper bounds with t=t_(n-1), D=n+t, y=(k+t)/(D+1).
The update equals y+(1/2-y)/D^2. Raising t by 1/n increases y by
(1-y)/(n(D+1+1/n)), enough since n(D+1+1/n)<=2D^2 for n>=2.

Now take a single uniform step followed by optimal continuation. The
loss vs optimal from that state is exactly e_n(k)=4(P_(n-1)(k)-k/n)^2,
including exhausted states with zero loss. Thus
 D_n(k)=V_n(k)-U_n(k/n)=sum_{m=2..n} E[e_m(Hypergeom(n,k,m))].
The terms are nonnegative and uniformly bounded by 4(H_(m-1)-1)^2/m^2,
a summable sequence. Replacing the inner laws by Binom(m,p) and
summing to infinity gives a continuous symmetric limiting profile F(p),
positive on the interior (already m=3), zero at endpoints. Convergence
of D_n(k)-F(k/n) is uniform: truncate, then couple samples with and
without replacement at cost <=m(m-1)/(2n) per fixed m. This concerns a
difference of normalized information values, not physiological effects.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb
import csv
import numpy as np
import pandas as pd
from measure_source import ROOT

def tail(N,h):
    c=F(h)-F(2*N,N+1)
    if c<1:raise ValueError('start farther out')
    return c*c/N**2+(c*c+2*c+2)/N
def universal(N=20000,S=10**15):
    # All sums rounded upwards by Python arbitrary-size integer arithmetic.
    h=t=0
    def up(a,b):return (a+b-1)//b
    for n in range(1,N+1):
        h+=up(S,n)
        if n==1 or n==N:continue
        v=h*(n+1)-2*S*n
        assert v>=0
        t+=up(v*v,S*n*n*(n+1)**2)
    rest=tail(N,F(h,S))
    return F(t,S),rest
def exact_binary(n0):
    z=[F(0)];h=F(0)
    for n in range(1,n0+1):
        h+=F(1,n)
        v=[F(0)]
        for a,b in zip(z,z[1:]):
            p=(4+a-b)/8
            assert 0<=p<=1
            v.append(a*p+b*(1-p)+4*p*(1-p))
        v.append(F(0));z=v
        if n>1:
            d=max(z[k]-F(4*k*(n-k),n*(n-1))*(n-h)for k in range(n+1))
            yield n,d
def validate_binary(path):
    with path.open()as stream:a=[{k:int(x)for k,x in r.items()}for r in csv.DictReader(stream)]
    assert a[-1]['horizon']==262144
    d=dict(exact_binary(16))
    tight=[];mx=F(0)
    lo=hi=0;j=1
    for r in a:
        S=r['scale'];n=r['horizon']
        assert S==1<<41 and r['visited']==n*n//4
        while j<=n:lo+=S//j;hi+=(S+j-1)//j;j+=1
        assert lo==r['harmonic_lo']and hi==r['harmonic_hi']
        if n<=16:
            mx=max(mx,d[n])
            assert r['last_lower']<=d[n]*S<=r['last_upper']
            assert r['lower']<=mx*S<=r['upper']
        if n<16:continue
        t=tail(n,F(hi,S))
        tight.append(dict(horizon=n,through_lower=float(F(r['lower'],S)),
          through_upper=float(F(r['upper'],S)),tail=float(t),all_upper=float(t+F(r['upper'],S))))
    assert F(a[-1]['lower'],S)>F(32178,100000)
    assert F(a[-1]['upper'],S)+t<F(32235,100000)
    return pd.DataFrame(tight)

def quadratic_value(q):
    return 1.-q@q
def simplex(v):
    u=np.sort(v)[::-1];r=np.arange(1,len(u)+1)
    t=max((u.cumsum()-1)/r)
    assert (u>t).any()
    return np.maximum(v-t,0.)
@lru_cache(None)
def value(x):
    if len(x)<=1:return 0.
    a=[]
    for k in range(len(x)):
        z=list(x);z[k]-=1
        a.append(value(tuple(sorted(q for q in z if q>0))))
    v=np.array(a)
    p=simplex(v/2)
    return quadratic_value(p)+p@v
def partitions(n,k=1):
    if not n:yield ();return
    for a in range(k,n+1):
        for z in partitions(n-a,a):yield (a,)+z
def gini_tests(maxn=28):
    g=np.random.default_rng(20261226)
    h=1.;A=0.;bound=0.
    for n in range(2,maxn+1):
        alpha=1-n*A/(n-1)**2;prior=A
        bound+=(h/(n-1)-2/n)**2
        h+=1/n;A=n*(n-h)/(n-1)
        a=[];e=[]
        for x in partitions(n):
            k=len(x)
            if k==1:continue
            c=k/(k-1)
            p=np.asarray(x)/n
            v=value(x);u=A*quadratic_value(p)
            a.append(c*(v-u))
            assert -1.e-9<=a[-1]<=bound+1.e-9
            q=g.dirichlet(np.ones(k))
            z=p-1/k
            R=(n*p-np.eye(k))/(n-1)
            y=quadratic_value(q)+prior*q@(1-(R*R).sum(1))-u
            d=q-p+alpha*z
            e.append(abs(y-alpha**2*(z@z)+d@d))
        assert max(e)<1.e-9
        yield dict(n=n,partitions=len(a),maximum=max(a),bound=bound,error=max(e))
def binary_tests(n0=2048):
    # Distinct gradient recursion, elementary one-step and limit checks.
    from quota_information import binary_inventory
    old=np.array([0.,1.]);t=0.;loss=np.zeros(1)
    h=0.;prof=np.zeros(5)
    for n,v,u,p in binary_inventory(n0):
        h+=1/n
        here=old[1:]-old[1:]**2/2+old[:-1]**2/2
        if n==1:t=0.
        else:t+=1/n
        ids=np.arange(1,n+1)
        assert np.all(here>=ids/(n+1+t)-1.e-11)
        assert np.all(here<=(ids+t)/(n+1+t)+1.e-11)
        gap=np.max(abs(here-(4-np.diff(v))/8))
        assert gap<1.e-10
        x=np.arange(n+1)/n
        e=4*(old-x)**2
        loss=x*np.r_[0.,loss]+(1-x)*np.r_[loss,0.]+e
        assert np.max(abs(loss-(v-u)))<1.e-8
        old=np.r_[0.,here,1.]
        if n>1 and n&(n-1)==0:
            yield dict(n=n,maximum=loss.max(),balanced=loss[n//2],error=gap,
                      hypergeometric_error=max(abs(loss-v+u)))
def run():
    out=ROOT/'results/S362'
    t=validate_binary(out/'integer.csv');t.to_csv(out/'certificate.csv',index=False)
    print(t.tail(3).to_string(index=False))
    s,r=universal()
    assert s+r<F(3,5)
    b=pd.DataFrame([dict(length=20000,series_through=float(s),tail=float(r),upper=float(s+r),
       proof_upper_numerator=str((s+r).numerator),proof_upper_denominator=str((s+r).denominator))])
    b.to_csv(out/'universal.csv',index=False)
    print('any K',float(s+r))
    z=pd.DataFrame(gini_tests());z.to_csv(out/'multiclass.csv',index=False)
    q=pd.DataFrame(binary_tests());q.to_csv(out/'profile.csv',index=False)
    print('Gini partitions',z.partitions.sum(),'max expansion error',z.error.max())
    print('binary',q.tail(1).to_string(index=False))
if __name__=='__main__':run()
