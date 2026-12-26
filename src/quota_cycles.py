"""S290. When does fixing the target count reveal the assignment?

Count Graph (S289) gives a random planted matching. Contract the planted
edges to obtain a digraph without loops. Independent rows choose exchangeable
random subsets of other vertices. Edges in a row are NOT independent.
Everything here is about experimental schedules, not a model for physiology.

A complementary finite recursion quantifies individual targets. Write b(j)
for the probability a row avoids j specified other vertices and f(s) for
the probability that all s other vertices in an induced set with a root
can reach that root. A vertex is its own ancestor here only via a nonempty
cycle, so exclude the root when forming its ancestor set S. For a specified
set of s ancestors among m other vertices, the probability is
        f(s) b(s+1)^(m-s).
Every ancestor must reach the root within S plus the root, every outsider
must avoid this set, and different source rows are independent. Sum over
all S to get 1, hence f(0)=1 and determine f(m) recursively. The row of the
root has not yet been used. The root is forced iff this row avoids S, i.e.,
with probability b(s). Weight the summands by this probability. This avoids
enumerating exponentially many full assignments or drawing new observations.

Asymptotics for the independent filler construction only. Write p for one
off-diagonal edge probability, lambda = limit K p. For finite lambda>0,
r grows as K^2/(2 pi lambda^2). For any fixed j the probability of j stated
edges leaving the same row equals
  ((K-1)r)! (K-1-j)^((K-1-j)r) /
    (((K-1-j)r)! (r!)^j (K-1)^((K-1)r)).
By Stirling this is (2 pi r)^(-j/2) sqrt((K-1)/(K-1-j)) (1+o(1)),
so asymptotically p^j. The finite dependence matters even though these
fixed-order ratios converge to one.

The standard directed cycle argument now applies. The expected number
of simple cycles of length l>=2 is (K)_l p^l/l (falling factorial).
For bounded lengths, joint factorial moments of counts converge to the
independent Poisson ones with rates lambda^l/l. Indeed disjoint cycles
use distinct rows, and a union of distinct cycles sharing vertices has
more arcs than vertices. A fixed shape with v vertices and e arcs
contributes O(K^(v-e)) by the fixed j computation. In particular bounded
cycles are disjoint with probability tending to one.

If lambda<1, long cycles can be discarded by the summable first-moment
bound above (also covers lambda=0). Let mu=-log(1-lambda)-lambda.
  * Probability of unique identification -> exp(-mu)=(1-lambda)exp(lambda).
  * With no overlapping cycles, any subset of cycles independently gives
    one matching. Thus the log2 number of matchings converges to Poisson(mu).
    Its expectation tends to mu: for an upper bound use the total number of
    simple cycles; for a lower bound use the disjoint bounded-length ones.
    The Bayes probability of full assignment success -> exp(-mu/2).
  * Expected number of unforced vertices -> lambda^2/(1-lambda), by the
    same argument weighting each cycle by its length. The expected number
    of marginal errors tends to half this value: independent cycle toggles
    give exactly two equiprobable options, and overlap/long-cycle contributions
    vanish in mean by bounded-length second moments and the same tail bound.

For 1<=lambda<infinity, first take any finite length bound, then increase
it. The mean number of short disjoint cycles becomes arbitrarily large.
Hence the number of matchings diverges in probability, so both uniqueness
and Bayes full recovery go to zero. For Kp -> infinity the same holds:
count reciprocal pairs. Relative variance of their number is
O(1/(Kp)^2+1/(Kp)) since an overlapping pair of reciprocal pairs has
probability <= p^3. The number of reciprocal pairs alone lower bounds the
number of nonidentity matchings. These statements do not imply failure
of per-position prediction. Individual forcing below is computed using
the finite recursion, with no independent-arc approximation.

The planted matching and Poisson short-cycle ideas have substantial prior
literature (see catalog/matching_search.csv). Here the work lies in deriving
the dependent row law for these randomized experiments and tracking what
it entails for different units of disclosure and inference.
"""
from math import comb,log,log1p,exp,pi
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import sys
import mpmath as mp
from count_graph import analytic,exclude,graph_law
ROOT=Path(__file__).resolve().parents[1]

def finite(b):
    """b[j] = row avoidance. Works with fractions or arbitrary precision."""
    n=len(b)
    zero=0*b[0];one=b[0]
    f=[one];u=[one];dist=[]
    for m in range(1,n):
        dist=[comb(m,s)*f[s]*b[s+1]**(m-s)for s in range(m)]
        f.append(one-sum(dist,zero))
        dist.append(f[-1])
    prob_forced=sum((p*b[j]for j,p in enumerate(dist)),zero)if n>1 else one
    for t in range(1,n+1):
        u.append(sum(((-1)**(j+1)*comb(t,j)*b[t-1]**j*u[t-j]for j in range(1,t+1)),zero))
    return u[-1],n*prob_forced

def parameter(k,r):
    if k<2 or r<1:raise ValueError
    q=k-1
    with mp.workdps(70+k):
        @lru_cache(None)
        def a(v):
            return mp.loggamma(v+1)-v*mp.log(max(1,v))
        inc=[mp.exp(a(q*r)-a((q-j)*r)-j*a(r)) for j in range(k)]
        b=[mp.fsum((-1)**j*comb(s,j)*inc[j]for j in range(s+1))for s in range(k)]
        u,f=finite(b)
        assert -1.e-12<=u<=1+1.e-12 and -1.e-12<=f<=k+1.e-12
        return float(inc[1]),float(max(u,0)),float(max(f,0))

def transitive(x):
    """Positive-length directed reachability. One uint64 mask per source."""
    x=np.asarray(x,bool)
    n,k,j=x.shape
    if not 2<=k<=64 or j!=k-1:raise ValueError
    bits=np.uint64(1)<<np.arange(k,dtype=np.uint64)
    spread=bits[np.where(~np.eye(k,dtype=bool))[1].reshape(k,k-1)]
    reach=(x*spread).sum(2,dtype=np.uint64)
    for i,b in enumerate(bits):
        reach|=np.where(reach&b,reach[:,i,None],np.uint64(0))
    return (reach&bits)==0

def sample(k,r,N,rng):
    q=k-1
    result=[];marginal=[];joint=[]
    for start in range(0,N,128):
        c=rng.multinomial(q*r,[1/q]*q,size=(min(N-start,128),k))
        mask=c==r
        result.append(transitive(mask).sum(1))
        d=mask.sum(2)
        marginal.append(d.mean(1)/q)
        joint.append((d*(d-1)).mean(1)/q/(q-1))
    z=np.concatenate(result);one=np.concatenate(marginal);two=np.concatenate(joint)
    def se(x):return x.std(ddof=1)/np.sqrt(N)
    return dict(draws=N,unique_sim=(z==k).mean(),unique_se=se(z==k),
          forced_sim=z.mean(),forced_se=se(z),p_sim=one.mean(),row_corr_term=(two.mean()-one.mean()**2))

def run():
    dst=ROOT/'results/S290';dst.mkdir(exist_ok=True)
    keys=[(5,8)]+[(k,max(1,round(k*k/(2*pi*t*t))))for k in [5,12,32,64]for t in [.35,.7,1.,1.4,2.]]
    rng=np.random.default_rng(290)
    rows=[]
    for k,r in dict.fromkeys(keys):
        p,u,f=parameter(k,r)
        t=k*p
        pred=(1-t)*exp(t)if t<1 else 0.
        v=sample(k,r,6000 if k>=32 else 16000,rng)
        rows.append(dict(K=k,r=r,edge=p,rate=t,unique=u,forced=f,forced_fraction=f/k,limit_at_rate=pred,**v))
    x=pd.DataFrame(rows)
    assert np.max(abs(x.unique-x.unique_sim)/(x.unique_se+1/x.draws))<7
    x.to_csv(dst/'simulation.csv',index=False)
    print(x[['K','r','rate','unique','unique_sim','limit_at_rate','forced','forced_sim']].round(5).to_string(index=False))
    rows=[]
    for k in (4,8,16,32,64,96):
        for r in (1,2,4,8,16,32,64,128,256,512,1024,2048,4096):
            p,u,f=parameter(k,r)
            rows.append(dict(K=k,r=r,n=k*r,p=p,rate=k*p,unique=u,forced=f,
                     marginal_floor=1/k+f/k*(1-1/k),forced_fraction=f/k))
    pd.DataFrame(rows).to_csv(dst/'finite.csv',index=False)
if __name__=='__main__':run()
