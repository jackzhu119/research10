"""S334. Exact drift invariance and null efficiency of sequential minors.

Setting
-------
Use the S327 no-look-ahead model, n labels, p features, fresh uniform
order pi. The direct response is Z (n x p), its centered part P Z.
The reading at t is z_{pi[t]} plus an arbitrary function of past labels
and external randomness independent of the order. This includes arbitrary
exogenous correlated noise. As in S327 one may additionally allow adapted
innovations with the specified conditional mean and fresh next draws.
Assume moments used exist. Require the statistic to be unchanged by
Y -> Y+D A for every A, for each pi. D (n x b) is deterministic, possibly
empty or rank-deficient. Fix any positive definite K (n x n).

Construction
------------
Time t is available iff rank D[:t+1] = rank D[:t] (zero based).
At each such time, let q_t be the minimum K-norm vector supported
on 0..t, orthogonal to D, and with entry 1 at t. Set a_t^2=1/(q_t'K q_t).
Then H with rows a_t q_t' is a basis of the left null space of D
and H K H' = I: every previous row is a feasible variation. Write
v_t = e_{pi[t]} - mean_{j>=t} e_{pi[j]}. Its squared norm l_t equals
(n-t-1)/(n-t). These are orthogonal across t, with the final one zero.
Set F to have columns a_t v_t and X=F H Y. The nonzero eigenvalues
of FF' are exactly d_t=a_t^2 l_t at available nonfinal times.
For 1<=k<=min(n-1,p), set rho_k=e_k(d)/C(n-1,k).

If rho_k>0, C_k(X)/rho_k is unbiased for every kth minor of P Z.
Here C_k is the rectangular compound matrix. Indeed, q_t'Y is the
current reading plus a predictable linear combination of past readings.
Cauchy-Binet gives one term per time subset. By the S327 identity
v_t=l_t u_t, its expectation is C_k(P Z) times the product of selected
d_t divided by C(n-1,k). The same argument gives E C_k(FF')=rho_k C_k(P)
by taking the response equal to the label one-hot minus the mean remaining.
If rho_k=0, even nonlinear estimation of the whole compound subject
to invariance is impossible. The effective capacity is n-rank(D)
minus one iff the last row does not increase rank (otherwise subtract
zero), capped by p. Rank need not grow early.

Efficiency proof
----------------
Take the null Y independent of pi with matrix-normal law MN(0,K,S),
S arbitrary positive definite. Consider ALL measurable shift-invariant
estimators unbiased under the history model, with finite null variance.
At this null the displayed estimator has minimum covariance in Loewner
order. This holds simultaneously for every linear combination of
minors, even mixing orders, and is unique up to null sets.

For a least-favorable submodel keep Gaussian noise and choose the means
m_t=z_{pi[t]} on rank-increasing rows, and on available rows recursively
m_t=v_t'Z - sum_{j<t} q_t[j] m_j. This is allowed: v_t'Z-z_{pi[t]}
is minus the mean over labels remaining BEFORE the draw, hence predictable.
Invariance implies the statistic is a function of pi and E=H Y alone.
Conditionally on pi, E has row-independent Gaussian law with mean F'Z
and row covariance S. Apply det(partial/partial Z_{I,J}) at zero to
its likelihood ratio. In the exponential's linear term this gives
det((F E S^{-1})_{I,J}). Every term from a quadratic contraction is zero
after alternation: (FF')_{ab}(S^{-1})_{cd} is symmetric under exchanging
the two column indices. Differentiation is valid in L2 near zero for
this finite mixture of Gaussian location families.

If an unbiased competitor and our estimator have the same expectation
for every Z, their difference is thus orthogonal under the null to every
minor of F E S^{-1}, hence by Cauchy-Binet to every minor of X=F E.
This proves the covariance assertion, with equality only if the difference
vanishes a.s. If rank F<k these scores are identically zero, whereas
the same derivative of det((P Z)_{I,J}) equals k! det(P[I,I])>0.
Even mere integrability on the Gaussian submodel suffices for this
impossibility by exponential domination. Gaussian moment contraction
gives null covariance for estimates indexed (I,J),(L,M) of equal order k:
k! det(P[I,L]) det(S[J,M]) / rho_k. Distinct orders are uncorrelated.

This is local precision at the specified null, not uniform dominance.
For other temporal covariances, unplanned future overlap, history by
current-item interactions, dependent order reuse, or data-selected D,K,
the same efficiency statement does not follow. D and K may be fixed
using independent data prior to randomization. The Gaussian assumption
is used for the efficiency bound, not the unbiasedness.
"""
from dataclasses import dataclass
from math import comb
import numpy as np
from sequential_minor import order,compound

def elementary(x,k):
    v=np.asarray(x,float)
    if v.ndim!=1 or k<0:raise ValueError('dimension')
    a=np.zeros(k+1);a[0]=1.
    for z in v:a[1:]+=z*a[:-1]
    return a

def rank(D):
    return 0 if not D.size else int(np.linalg.matrix_rank(D))

@dataclass(frozen=True)
class Basis:
    time:np.ndarray
    H:np.ndarray
    a:np.ndarray
    l:np.ndarray
    @property
    def n(self):return self.H.shape[1]
    @property
    def capacity(self):return int(np.sum(self.l>0))
    @property
    def d(self):return self.l*self.a**2
    def rho(self,k):
        if k<1 or k>self.capacity:raise ValueError('unavailable order')
        return elementary(self.d,k)[k]/comb(self.n-1,k)
    def F(self,pi):
        pi=order(pi)
        if len(pi)!=self.n:raise ValueError('wrong panel length')
        t=self.time
        V=(np.arange(self.n)[:,None]>=t)
        return ((np.eye(self.n)[:,t]-V/(self.n-t))*self.a)[pi.argsort()]
    def X(self,pi,Y):
        return self.F(pi)@(self.H@Y)
    def estimate(self,pi,Y,k):
        return compound(self.X(pi,Y),k)/self.rho(k)
    def least_favorable(self,pi,Z):
        pi=order(pi)
        if len(pi)!=self.n or len(Z)!=self.n:raise ValueError('length')
        m=np.asarray(Z,dtype=float)[pi].copy()
        for b,t in enumerate(self.time):
            m[t]-=Z[pi[t:]].mean(axis=0)
            m[t]-=(self.H[b,:t]@m[:t])/self.a[b]
        return m

def basis(n,D=None,K=None):
    if n<2:raise ValueError('panel')
    D=np.empty((n,0))if D is None else np.asarray(D,dtype=float)
    K=np.eye(n)if K is None else np.asarray(K,dtype=float)
    if D.ndim!=2 or D.shape[0]!=n or K.shape!=(n,n):raise ValueError('shapes')
    if not np.isfinite(K).all()or not np.isfinite(D).all():raise ValueError('finite')
    if not np.allclose(K,K.T,rtol=1.e-12,atol=1.e-12):raise ValueError('symmetric')
    np.linalg.cholesky(K)
    r=0;rows=[];times=[]
    for t in range(n):
        new=rank(D[:t+1])
        if new>r:
            assert new==r+1
            r=new
            continue
        if new!=r:raise ValueError('unstable design')
        q=np.zeros(n);q[t]=1
        if t and r:q[:t]=np.linalg.lstsq(D[:t].T,-D[t],rcond=None)[0]
        if rows:
            A=np.stack(rows)
            for _ in range(2):q-=(A@(K@q))@A
        rows.append(q/np.sqrt(q@K@q))
        times.append(t)
    H=np.asarray(rows).reshape(-1,n);t=np.asarray(times,int)
    np.testing.assert_allclose(H@D,0,atol=2.e-9*max(1.,np.linalg.norm(D)))
    np.testing.assert_allclose(H@K@H.T,np.eye(n-r),atol=2.e-9,rtol=2.e-9)
    a=H[np.arange(len(H)),t]
    return Basis(t,H,a,(n-1-t)/(n-t))
