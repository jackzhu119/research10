"""S364. When can a different order buy first-order information?

There are K>=2 symbols, positive fixed frequencies p with exact integer
counts n*p, fixed length L>=1. At EVERY t<=n-L+1 let P_t be the law
of the next L symbols given the whole observed prefix. Reward is H(P_t)
where H is 1/sum W(w)^2/P(w), zero on incomplete support. W is a fixed
strictly positive normalized absolute contrast on K^L words. The exact
optimum V_n maximizes the expected sum. The criterion applies to a
common slope comparing histories under equal variance with assignment
chosen independently of response shocks. In the most recent-time
regression, the nuisance can be an arbitrary mean vector on L-words
orthogonal to the specified contrast at EACH pre-word prefix. Conditional
score innovations at their final response times have zero cross terms
under the martingale error model, even though the assignment windows
overlap. The projected regressors themselves need not be uncorrelated.
No unrestricted within-word latent outcome confounding is covered.
This is design information, not evidence of a psychophysiological effect.

A. Capacity. Define C as the largest expected H given the infinite past
among stationary symbol processes with marginal p. Then
           V_n/n <= C ,    V_n/n -> C .
For finite past length m, maximize the expected H over distributions of
m+L symbols with identical first/last (m+L-1)-marginals, one-letter
marginal p. Call this C_m. Stationary extension by the (m+L-1)-step
Markov chain is immediate, allowing arbitrary transitions at unseen
histories. H is concave and homogeneous on nonnegative measures, e.g.
the infimum of sum P_i z_i^2 over sum W_i z_i=1. Thus C_m decreases by
conditioning/Jensen. Conditional probabilities converge by bounded
martingale convergence. The infinite-past reward is the infimum of
continuous finite-past rewards, so attains its maximum by compactness.

Concatenate independent n-blocks from an optimal finite policy with a
uniform random phase. Reveal phase as extra conditioning; at least all
internal starts retain their reward. This proves V_n/n<=C. Similarly
concatenate m+L blocks from a C_m optimizer. Each of its m+1 internal
starts earns at least C_m by stationarity and Jensen, proving
            C_m * (m+1)/(m+L) <= C <= C_m.
To achieve exact n*p, generate independent full b-blocks (b=m+L) using
that optimizer and a truncated block. At the first depletion fill all
remaining quotas by any feasible rule. This agrees up to depletion under
a coupling. For clarity about prefixes just before depletion: H is
Lipschitz with constant 1/min(W)^2 in l1 (use a minimizing nonnegative
z_i<=1/W_i). Hence the change in expectation for windows straddling
depletion is bounded by a constant times the probability of hitting it
within L, summing to O(L) with constants depending on W. Lost starts
after depletion cost at most the expected number of remaining slots.
At time t, exhaustion implies a deviation >= (n-t) min(p) from the
mean t*p for some symbol in the original independent-block stream.
The bounded independent sum inequality gives at most
 K exp(-2(n-t)^2 min(p)^2/(n*b)), as sum block sizes squared <= n*b.
Total lost starts are O(sqrt(n*b)+L). Block edges and the remainder
cost O(n*(L-1)/b+b). Take b of order n^(1/3) to obtain an explicit
O(n^(2/3)) total discrepancy for fixed p,K,L,W. With fixed finite
Markov memory and strictly positive transitions, the same truncation
argument gives o(n) loss by the law of large numbers and boundedness.

B. Exact test for LINEAR gain over shuffling. R=p tensor ... tensor p.
The uniform shuffle achieves n H(R)+O(log n) by Taylor expansion of
the without-replacement word probabilities (see below). Let A contain
the equal-prefix/suffix flow balances on L-words, and their first
letter indicators. Set g=grad H(R)=H(R)^2*(W/R)^2 entrywise. Then
              C=H(R)  iff  g is in row(A).
Indeed any feasible stationary word perturbation D satisfies AD=0.
If g is in the row space, concavity gives C<=C_0<=H(R), attained by
independent draws. Otherwise choose D as the orthogonal projection of
g onto ker A. R+eD is positive stationary for small e>0, with marginal p.
Its (L-1)-step Markov extension has conditional distributions R+O(e)
uniformly in past contexts. Taylor expansion and averaging give H(R)
+ e g'D + O(e^2) with g'D>0. This is strict at a genuinely attainable
stationary process, not merely an upper relaxation. Consequently the
advantage over the uniform permutation is linear in n exactly when the
residual is nonzero. The condition also works for other continuous
concave criteria smooth near R (use uniform continuity for the limit).

For W=q tensor ... tensor q and L>=2 this is equivalent to q!=p for
a strict improvement. In fact a stationary chain T_ij=(1-r)p_j+r 1_i=j
has derivative in r at 0 of expected conditional reward
 (L-1) H(R)^2 Var_p[(q_i/p_i)^2] (sum q_i^2/p_i)^(L-2).
The first transition perturbation averages to zero. Each internal
transition contributes the displayed variance times the other factors.
Thus the direction exists at any alphabet size. It need not be the
best finite-sample rule and can lose badly at short horizons.

C. Matched case W=R. For fixed p,K,L all overlapping starts satisfy
       V_n = U_n + O(1) = n - L*(K-1)*log n + O(1)
where U is the uniform permutation. At m slots left, proportions y,
the shuffle probabilities equal y^L + O(1/m) uniformly by a coupling
that allows repeated indices. E y=p; Cov(y)=(n-m)/(m*(n-1))*S(p)
with S(p)=diag(p)-pp'. By concentration E||y-p||^3=O(m^-1.5).
For any W expand H near R on a fixed compact interior neighborhood,
using exponential tails outside. This gives the O(log n) error in B.
For W=R, H(R+d)=1-sum d_w^2/R_w + O(||d||^3) on sum d=0.
The derivative of y^L in a tangent direction h has squared weighted
norm L sum h_i^2/p_i by independent mean-zero scores. Thus expected
loss is L*(K-1)*(n-m)/(m*(n-1)) + O(m^-1.5). Summation proves U.

For an upper bound split starts by t mod L into L disjoint-window
problems. For each residue condition on the initial <L draws, leaving
m slots, y=p+O(1/n), and allow an arbitrary final remainder <L.
Each complete word draws a fraction of labels B_w=counts(w)/L and
moves y to Y_w=y+L*(y-B_w)/(m-L). Write
      F(y)=max{H(P): E_P B=y}.
F is bounded concave. At p, F=1 with unique maximizing R. Smoothness
and strong tangent concavity hold locally, since the full-support
constrained optimum continues smoothly by the nonsingular bordered
Hessian on independent constraints. In detail its local quadratic loss
is min sum d_w^2/R_w with E_d B=h, sum d=0. The minimal correction is
d_w=R_w sum_{j=1}^L h_{w_j}/p_{w_j}, by direct substitution and
orthogonality to every mean-preserving perturbation. This gives
-F''(p)[h,h]/2=L sum h_i^2/p_i. With optimal P*(y) near p define
 a(y)=-trace(F''(y) Cov_{P*(y)}(B))/2.
Thus a(p)=K-1 because Cov_R(B)=S(p)/L. Use smooth 0<=b<=a, equal
near p and zero outside this local region. Use candidate potential
          (m/L) F(y) - b(y) log(m/L).
When b=0, Jensen gives nonnegative Bellman slack (for m>=2L). On
its support let s=m/L and d=||P-P*(y)||. The one-word fluid tangent
slack F(y)+grad F(y)'(E_P B-y)-H(P) is at least c*d^2 by the Lagrange
equations and strict local curvature of H on an initial fraction of
each segment. The remaining fluid slack from Y_w is a(y)/s +
O(d/s+s^-2), by Taylor. The log term contributes -b(y)/s +
O((1+log s)*(d/s+s^-2)). Completing the square leaves a summable
lower bound -C*(1+log^2 s)/s^2. Bound terminal s<2 separately.
This proves an upper bound n/L-(K-1)log n+O(1) per residue, completing
the claim without needing simultaneous optimizers of the subproblems.
Nonproduct row-space cases need not have this same penalty.
"""
import numpy as np
from itertools import product
from math import prod
from scipy.optimize import minimize_scalar
from measure_source import ROOT
import pandas as pd

def words(k,L):
    return np.array(list(product(range(k),repeat=L)),int).reshape(k**L,L)
def tensor(p,L):
    return np.prod(np.asarray(p)[words(len(p),L)],axis=1)
def reward(P,W=None):
    P=np.asarray(P,float)
    if W is None:W=np.ones(P.shape[-1])/P.shape[-1]
    W=np.asarray(W,float)
    a=np.all(P>0,axis=-1)
    return np.where(a,1/np.sum(W**2/np.where(P>0,P,1.),axis=-1),0.)
def flow(k,L):
    d=k**(L-1)
    return np.vstack([np.kron(np.eye(d),np.ones((1,k)))-np.tile(np.eye(d),(1,k)),
                       np.kron(np.eye(k),np.ones((1,d)))])
def projected(p,L,W):
    k=len(p);A=flow(k,L);R=tensor(p,L)
    g=(reward(R,W)*W/R)**2
    return g-A.T@np.linalg.lstsq(A.T,g,rcond=None)[0]
def stationary(d,k,L,W):
    # d is the stationary L-word distribution, history memory L-1.
    r=d.reshape((-1,k))
    m=r.sum(axis=1);T=r/m[:,None]
    a=words(k,L)
    u=np.arange(len(m))[:,None]
    P=np.ones((len(m),len(a)))
    for x in a.T:
        P*=T[u,x]
        u=(k*u+x)%len(m)
    np.testing.assert_allclose(P.sum(1),1.,atol=1.e-11)
    np.testing.assert_allclose(m@P,d,atol=1.e-11)
    return m@reward(P,W)
def first_order(r,p,L,W):
    T=(1-r)*p[None,:]+r*np.eye(len(p));a=words(len(p),L)
    P=T[:,a[:,0]]*np.prod(T[a[:,:-1],a[:,1:]],axis=1)
    return p@reward(P,W)
def markov(p,L,q=None):
    p=np.array(p,float);k=len(p)
    q=np.ones(k)/k if q is None else np.array(q,float)
    W=tensor(q,L);R=tensor(p,L)
    f=lambda r:first_order(r,p,L,W)
    bounds=(-min(p/(1-p)),1.)
    z=minimize_scalar(lambda r:-f(r),bounds=bounds,method='bounded',
                           options={'xatol':1.e-12})
    r=0. if abs(f(0)+z.fun)<1.e-13 else z.x
    h=1.e-6;x=(q/p)**2
    slope=(L-1)*f(0)**2*(p@(x-p@x)**2)*(p@x)**(L-2)
    deriv=(f(h)-f(-h))/(2*h)
    assert abs(deriv-slope)<1.e-8
    delta=projected(p,L,W)
    assert abs(f(0)-reward(R,W))<1.e-12
    return dict(p='-'.join('%.5g'%y for y in p),K=k,L=L,matched=np.allclose(p,q),
           iid=f(0),derivative=slope,err=abs(slope-deriv),projection=np.linalg.norm(delta),
           rho=r,chain=f(r),rate=f(r)-f(0))
def checks():
    r=np.random.default_rng(364)
    for k,L in [(2,1),(2,2),(2,3),(2,5),(3,2),(3,3),(4,2)]:
        A=flow(k,L)
        for i in range(30):
            p=r.dirichlet(np.full(k,6.));R=tensor(p,L)
            W=r.dirichlet(np.full(k**L,4.))
            if i%3==0:
                u=A.T@r.normal(size=len(A));W=R*np.sqrt(u-u.min()+1);W/=W.sum()
            D=projected(p,L,W);size=np.linalg.norm(D)
            assert np.linalg.norm(A@D)<1.e-8 and (size<1.e-9)==(L==1 or i%3==0)
            if size>1.e-9:
                h=1.e-4/np.max(abs(D/R))
                e=stationary(R+h*D,k,L,W)-stationary(R-h*D,k,L,W)
                err=abs(e/(2*h*size**2)-1)
                assert err<1.e-4
            else:err=0.
            yield dict(k=k,L=L,i=i,norm=size,relative_err=err)
def examples():
    for p in [[.5,.5],[1/3,2/3],[.25,.75],[.1,.9],[1/3]*3,
              [.5,.25,.25],[.1,.3,.6],[.4,.3,.2,.1]]:
        for L in [2,3,4]:
            yield markov(p,L)
            if min(p)!=max(p):yield markov(p,L,p)
def run():
    out=ROOT/'results/S364';out.mkdir(exist_ok=True)
    t=pd.DataFrame(checks());t.to_csv(out/'projection.csv',index=False)
    a=pd.DataFrame(examples());a.to_csv(out/'stationary.csv',index=False)
    print(len(t),t.relative_err.max())
    print(a[(a.L==2)|(~a.matched & (a.K==2))].round(7).to_string(index=False))
if __name__=='__main__':run()
