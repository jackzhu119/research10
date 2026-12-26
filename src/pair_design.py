"""S365. Propagate one inherited weight for overlapping pair information.

The randomizer chooses any feasible path distribution on a finite tree.
Subtrees with the same feasible future language may be represented by
a common state s. No latent index is revealed to the outcome model:
conditional probabilities always refer to the observed letter prefix.
Let W=w tensor w, w positive and normalized. Let f be the single symbol
harmonic reward with weight w. Given current probabilities p_i and next
probabilities t_i after i, the pair reward is exactly
    H = min_{z>=0, w'z=1} sum_i p_i z_i^2 f(t_i),
including absent symbols. The identity follows by weighted Cauchy and
extends by continuity. A final one-symbol subtree has no new pair.

Let V_s(u) be the optimal sum of expected pair rewards PLUS u>=0 times
f of the first probabilities in this subtree. For a *fixed* first law p,
the child policies control their future rewards and f(t_i). Future
rewards are concave continuous functions of full subtree path masses,
as sums of homogeneous concave prefix rewards. Applying minimax to
the compact convex child path simplexes and the nonnegative z simplex
(concave in policies, convex in z) gives
   G_s(p) = min_z sum_i p_i V_{s_i}(z_i^2),
   V_s(u) = max_p {u f(p) + G_s(p)}.
The first line is the optimal FUTURE pair total including the current
start, excluding the inherited bonus. G is concave. If an alternative
is absent both immediate bonuses are zero and the best continuation
has no inherited weight. For a leaf use V=0. The same formulas give
the correct one-symbol value if terminal children are given value zero.
The extra scalar is an optimization argument, not a new observation.

Recovery: at an optimal p and minimizing z one must use saddle policies,
not blindly choose an arbitrary maximizing child. In the interior with
binary equal weights and positive z, each maximizing child has a unique
first probability because u f is strictly concave, so gives the correct
slope by the envelope theorem. More generally mix maximizing policies
to meet the active first-order conditions. A saddle exists by minimax.

For product weights and overlapping L-word totals the same construction
uses V_s(u_1,...,u_{L-1}) adding u_j times the reward for the j-symbol
prefix. Split each j=2,...,L at its first symbol with an independent
z^(j), with u_L=1, omitting rewards longer than the remaining horizon.
The daughter inherited argument for length j-1 is u_j (z_i^(j))^2.
Minimize jointly over the z simplexes, maximize over p with u_1 f(p).
Only L-1 scalars are needed in addition to a sufficient feasibility state.
This does not claim that the optimal observable memory has length L-1.

Binary equal weights. Parameterize z=(d,2-d), 0<=d<=2. On a mesh of
M intervals (delta=2/M) approximate the FIRST line by its minimum over
mesh d, then optimize p exactly. This gives an upper bound. It has a
uniform analytic error bound O(n/M^2), even at the root u=0. To see it,
write Z(d)=V(d^2)=max_p G(p)+d^2 f(p), f(p)=4p(1-p). Let p_d be an
optimizer. For d>0 it is unique and Z'(d)=2d f(p_d). For e>d>0,
the mode stays on one side of 1/2, with
       (d/e)^2 |2p_d-1| <= |2p_e-1| <= |2p_d-1|.
The upper inequality follows by comparing the two optima. Opposite
sides are impossible by concavity of G. The lower follows by monotonicity
of the supporting slopes -d^2 f'(p_d), -e^2 f'(p_e), including endpoints
(use the supporting line from the constrained maximum). Equivalently
combine the two strong-concavity gaps in the optimality inequalities.
Consequently
 Z'(e)-Z'(d)<=2(e-d)f(p_d)+2e*(1-(d/e)^4)*(1-f(p_d))<=8(e-d).
The extension at zero has derivative 0. The same holds for the convex
combination Z0(d)*p+(1-p)*Z1(2-d), with interpolation error <=delta^2
by integrating this derivative bound. Taking its minimum on the mesh
costs at most that much. Max, min and expectation are nonexpansive.
Thus at horizon n the upper program differs from the exact value by
at most (n-1)*delta^2 in exact arithmetic. A root value is also checked
against a separate feasible law below and literal path SOCP bounds.

At mesh points store one implementing policy: take the maximizing p,
and after symbol i pass the active d or 2-d to the corresponding child.
For this actual law recompute the true, continuous local H from the two
daughter probabilities. This lower value needs no saddle approximation
assumption. We report the gap to the upper program. Tie choices can
affect the lower but not the upper. All programs here are floating point.
"""
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
def single(p):return 4*p*(1-p)
def pair(p,a,b):
    # a,b are child SINGLE rewards.
    u=p*a;v=(1-p)*b
    return np.divide(4*u*v,u+v,out=np.zeros_like(u+v,dtype=float),where=(u+v)>0)
@dataclass
class Plan:
    hi:np.ndarray
    lo:np.ndarray
    p:np.ndarray
    index:np.ndarray
    @property
    def first(self):return single(self.p)
def combine(A,B,M):
    if M<1:raise ValueError('mesh')
    u=(2*np.arange(M+1)/M)**2
    zero=np.zeros(M+1)
    if A is None or B is None:
        if A is None and B is None:return Plan(zero,zero,zero,zero.astype(int))
        C=B if A is None else A
        return Plan(zero+C.hi[0],zero+C.lo[0],zero+float(B is None),zero.astype(int))
    a=A.hi;b=B.hi[::-1]
    # Lines b_j+p*(a_j-b_j). As p decreases the active j increases.
    # Slopes at successive breaks straddle zero at the optimum.
    t=a-b
    s=np.diff(a);r=-np.diff(b)
    if min(s.min(),r.min())<-1.e-9:raise ValueError('monotonicity')
    if np.ptp(a)<1.e-13 and np.ptp(b)<1.e-13:
        p=np.where(u>0,np.clip(.5+t[0]/(8*np.where(u>0,u,1)),0.,1.),float(t[0]>0))
        j=np.zeros(M+1,dtype=int)
    else:
        c=np.divide(r,s+r,out=np.zeros_like(r),where=s+r>0)
        c=np.clip(c,0.,1.)
        if np.any(np.diff(c)>1.e-7):raise ValueError('convexity')
        c=np.r_[1.,c,0.]
        # First line j whose derivative at its left endpoint is >=0.
        low=np.zeros(M+1,dtype=int);hi=np.full(M+1,M,dtype=int)
        for _ in range(M.bit_length()):
            j=(low+hi)//2
            okay=t[j]+4*u*(1-2*c[j+1])>=0
            hi=np.where(okay,j,hi);low=np.where(okay,low,np.minimum(M,j+1))
        j=low
        p=np.where(u>0,.5+t[j]/(8*np.where(u>0,u,1)),(t[j]>0).astype(float))
        p=np.clip(p,c[j+1],c[j])
    h=single(p)
    upper=u*h+p*a[j]+(1-p)*b[j]
    def lower(l):
        return pair(p,A.first[l],B.first[M-l])+p*A.lo[l]+(1-p)*B.lo[M-l]
    v=lower(j)
    # Either neighbor is a possible implementable policy. Pick using
    # only subproblem values already computed before any experiment.
    best=j
    for m in (-1,1):
        q=np.clip(j+m,0,M);y=lower(q)
        best=np.where(y>v,q,best);v=np.maximum(v,y)
    if np.any(v+u*h>upper+1.e-8):raise ValueError('bounds')
    return Plan(upper,v,p,best)
def solver(M):
    @lru_cache(None)
    def node(i,j):
        return combine(node(i-1,j)if i else None,node(i,j-1)if j else None,M)
    return node
def path_law(paths,M,node):
    x=np.asarray(paths,int);n=x.shape[1]
    if not np.all(x.sum(1)==x[0].sum()):raise ValueError('inventory')
    k=x[0].sum();mass=[]
    for path in x:
        i=n-k;j=k;d=0;p=1.
        for bit in path:
            plan=node(i,j)
            p*=plan.p[d]if not bit else 1.-plan.p[d]
            h=plan.index[d]
            d=(h if not bit else M-h)if i*j else 0
            i-=int(not bit);j-=bit
        mass.append(p)
    assert abs(sum(mass)-1.)<1.e-9
    return np.array(mass)
