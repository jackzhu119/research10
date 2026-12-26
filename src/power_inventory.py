"""S363. Loss sensitivity for exact binary inventories.

Balanced n even. At each step Y=+1 or -1, u=E[Y | prefix]=2p-1.
Minimize L=sum E|u|^a over feasible laws. This is twice the excess
number of correctly predicted labels over n/2 at a=1, and the loss of
normalized Gini information at a=2. Those two interpretations generally
do not coincide. The a=1 optimum (fair until forced) is classical, e.g.
Blackwell & Hodges DOI 10.1214/aoms/1177706973. The n,k cost is
2 E|Bin(n,.5)-k|, with adjacent differences <=2. Indeed the Bellman
minimum is attained by fair draws in every nonterminal state by that
slope bound, and both boundary values equal n. At balance the optimum
is n binom(n,n/2)/2^n. The uniform-multiset rule is different.

RATES. For 1<=a<2 both the optimal and uniform losses are of order
n^(1-a/2). Their GAP also has that order. At a=2 both losses are log n
plus bounded remainders and their gap is bounded (S362). For a>2 the
two losses are bounded and at least one, since the final slot is known.
The subquadratic statement follows from three steps.

1. Any sequence of designs with L=o(n) has martingale
M=sum (Y-u) with predictable quadratic variation sum (1-u^2) equal to
n-o_P(n), since E sum u^2<=L. Bounded increments give M/sqrt(n) ->
standard normal by the martingale CLT. Exact balance means sum u=-M.
Jensen gives L>=n^(1-a) E|M|^a, hence liminf L/n^(1-a/2)>=E|Z|^a
for standard normal Z (also by truncation). Apply to the optimal law
after checking the uniform upper bound.

2. With r slots remaining let X_r be their required signed sum. Use
u=lambda X_r/r when |X_r|<r and the forced sign otherwise,
1/2<lambda<=1. Uniform sampling has lambda=1. Conditional expansion
of X_(r-1)^2 gives an upper bound (1-2 lambda/r) X_r^2+1 so
E X_r^2 <= r/(2 lambda-1) by backward induction for r>=1.
At r/n -> x in (0,1), probability of having exhausted by r is
O(1/r), since exhaustion is absorbing. Off this exceptional event,
X_r is the negative sum of martingale differences at s>r with
deterministic coefficients prod_{j=r+1}^{s-1}(1-lambda/j) converging
uniformly to (x/(s/n))^lambda. The martingale sum with these fixed
coefficients can be defined on ALL paths. Conditional variance error
over s>r divided by n tends to zero in L1 by the second moment bound.
Therefore X_r/sqrt(n) has limiting law N(0,v_lambda(x)) with
   v_lambda(x) = x (1-x^(2 lambda-1))/(2 lambda-1).
The same weak-limit substitution for u times sqrt(n) is valid since
the exceptions vanish. Uniform integrability for moments a<2 follows
from the second moment bound. For the sum, n^(a/2) E|u|^a <=
constant (n/r)^(a/2), an integrable envelope, also on forced steps.
Hence L/n^(1-a/2) converges to
 E|Z|^a lambda^a integral_0^1 v_lambda(x)^(a/2) x^(-a) dx.
At lambda=1 the integral is Beta(1-a/2,1+a/2). At a=1 the uniform
coefficient is sqrt(pi/2) vs the optimal sqrt(2/pi).

3. The derivative at lambda=1 of lambda^a/(2 lambda-1)^(a/2)
vanishes. For the remaining integrand the derivative inside the
integral is strictly positive on (0,1), locally dominated near lambda=1
by a constant times x^(-a/2) (|log x| x^c/(1-x^c) is bounded for
fixed c>0). Thus a fixed lambda slightly below 1 strictly improves
the leading coefficient for EVERY fixed 1<=a<2, giving the gap claim.
The mixed policy need not itself be optimal. For a>2, hypergeometric
concentration yields E|X_r/r|^a=O(r^(-a/2)) under uniform sampling,
which is summable. These rates are for exact balance, not arbitrary
imbalance, task learning, physiological gain, or repeated interactions.
"""
from itertools import product
from math import pi,sqrt,exp,lgamma,comb
import numpy as np
import pandas as pd
from scipy.special import beta
from measure_source import ROOT

def normal_moment(a):
    return 2**(a/2)*exp(lgamma((a+1)/2))/sqrt(pi)
def limit(a,w):
    if not (1<=a<2 and .5<w<=1):raise ValueError('regime')
    s=2*w-1
    return normal_moment(a)*w**a*beta((1-a/2)/s,1+a/2)/s**(1+a/2)
def decision(A,B,a):
    # Daughter losses. Positive bias selects the first more often.
    if a==1:return np.where(abs(B-A)>2,np.sign(B-A),0.)
    return np.sign(B-A)*np.minimum(1,abs(B-A)/(2*a))**(1/(a-1))
def table(a,n,weights=(1.,.75,.875)):
    if a<1 or any(w<0 or w>1 for w in weights):raise ValueError('parameters')
    opt=np.zeros(1);alternates=np.zeros((len(weights),1))
    for m in range(1,n+1):
        A=opt[:-1];B=opt[1:]
        z=decision(A,B,a)
        q=(1+z)/2
        opt=np.r_[float(m),abs(z)**a+q*A+(1-q)*B,float(m)]
        u=np.outer(weights,2*np.arange(1,m)/m-1)
        p=(1+u)/2
        vals=abs(u)**a+p*alternates[:,:-1]+(1-p)*alternates[:,1:]
        alternates=np.pad(vals,((0,0),(1,1)),constant_values=float(m))
        yield m,opt,alternates,q
def enumerate_check(n,k,a,q):
    total=cost=0.
    for y in product((0,1),repeat=n):
        j=k
        if sum(y)!=k:continue
        p=1.;c=0.
        for i,x in enumerate(y):
            r=n-i
            f=0. if j==0 else 1. if j==r else q[r][j-1]
            p*=f if x else 1-f
            c+=abs(2*f-1)**a
            j-=x
        total+=p;cost+=p*c
    assert abs(total-1)<1.e-10
    return cost
def checks():
    for a in [1,1.25,1.5,1.75,2,2.5,3]:
        q={}
        for n,opt,alts,p in table(a,10):
            q[n]=p
            for k in range(n+1):
                v=enumerate_check(n,k,a,q)
                assert abs(v-opt[k])<1.e-9
                if a==1:
                    b=2*sum(comb(n,j)*abs(j-k)for j in range(n+1))/2**n
                    assert abs(v-b)<1.e-10
                yield dict(power=a,n=n,k=k,value=opt[k],error=abs(v-opt[k]))
def run():
    out=ROOT/'results/S363';out.mkdir(exist_ok=True)
    t=pd.DataFrame(checks());t.to_csv(out/'check.csv',index=False)
    rows=[];finish=[]
    for a in [1,1.25,1.5,1.75,2,2.5,3]:
        for n,opt,values,q in table(a,8192):
            if n<2 or (n&(n-1)!=0 and n not in [9,40,48,80,96,200]):continue
            k=3 if n==9 else n//2
            m=opt[k];u,x,y=values[:,k]
            assert m<=min(u,x,y)+1.e-8
            if a==2:
                from math import fsum
                exact=n-(4*k*(n-k)/(n*(n-1)))*(n-fsum(1/j for j in range(1,n+1)))
                assert abs(u-exact)<1.e-7
            if a==1 and 2*k==n:
                exact=n*comb(n,k)/(1<<n)
                assert abs(m-exact)<1.e-8
            scale=n**(1-a/2)if a<2 else 1.
            rows.append(dict(power=a,n=n,k=k,best=m,uniform=u,gap=u-m,p75=x,p875=y,
                       normalized_best=m/scale,normalized_uniform=u/scale,normalized_gap=(u-m)/scale))
        if a<2:finish.append(dict(power=a,lower=normal_moment(a),uniform=limit(a,1.),
                   p75=limit(a,.75),p875=limit(a,.875)))
    r=pd.DataFrame(rows);r.to_csv(out/'rates.csv',index=False)
    z=pd.DataFrame(finish);z.to_csv(out/'limits.csv',index=False)
    print('path checks',len(t),t.error.max())
    print(z.round(6).to_string(index=False))
    print(r[r.n==8192].round(5).to_string(index=False))
if __name__=='__main__':run()
