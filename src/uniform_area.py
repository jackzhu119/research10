"""S314. A uniformly lower-variance unbiased e2 for two views.

n>=4; V is any common covariance of the independent centered measurement
errors in ALL 2n vector cells. The n signal vectors are arbitrary fixed
values, with a separate unknown offset allowed in each view. Identical
distributions, iid stimuli, noise symmetry and coordinate independence
are unnecessary. Denote d=(n-1)(n-2), P=I-11'/n. Write T=L_A-L_B,
Q=L_U-L_B in the complete S311 basis. Then

   e = e2(X' P Y/n) = d T/(2 n^2),
   e* = d/(2 n^2) [ T - g Q ],        g=(d-2)/(2d-1).

Both are unbiased for the fixed true e2 and invariant to view shifts.
Var(e*) <= Var(e) for every fixed true panel and every such error law,
strict if rank(V)>=2. For p=1 both are identically zero. This statement
does not extend automatically to other targets, other joint dependence
or unequal error covariances. It does not claim e* is UMVU.

Argument. Center the true signals z_i. Use raw uncentered noise cells.
In null_variance.support write w(i,k;j,l) for the signed alignment weight.
From that formula and exterior inner products
   <u wedge v, r wedge s> = (u.r)(v.s)-(u.s)(v.r),
we have
 Q = sum_{i,j,k,l} w(i,k;j,l) <x_i wedge y_k, x_j wedge y_l>,
 T = [tr(X'P Y)^2-tr((X'P Y)^2)]/d.
Only supports with i!=j, k!=l and disjoint {i,k},{j,l} contribute to Q.
Each statistic is multiaffine across the independent cells. Terms on
distinct sets of noise cells are orthogonal in L2 and need only second
moments. Let T_r,Q_r be their order-r noise terms. Q_0=0 and Q_1=0:
it vanishes on the diagonal and is symmetric in its two inputs.
For r=4, the null formula gives Cov(T_4,Q_4)=g Var(Q_4).

Order three. Consider X_i,X_j,Y_k noise vectors u,v,w with i<j.
Their counterparts under exchanging views have the same contributions.
Define
 L(t)=<u wedge w,v wedge t>, M(t)=<v wedge w,u wedge t>.
Their difference equals <u wedge v,w wedge t>. Under common covariance
L,M,L-M have equal second moments J(t) by permuting arguments.
Also E[L(s)M(t)]=J(s,t)/2 by symmetry and polarization. Define
 h=P_ik z_j-P_jk z_i,
 a=sum_l w(i,k;j,l) z_l, b=sum_l w(i,l;j,k) z_l.
On this support T_3=2(L-M)(h)/d, Q_3=2[L(a)+M(b)].
Direct substitution gives h=d(a-b). For k=i, a=[(n-1)z_j+z_i]/(n)_3
and b=0. For k=j interchange i,j and a,b. For k distinct from i,j,
 a=-[(n-2)z_j+z_i+z_k]/(n)_4, b=-[(n-2)z_i+z_j+z_k]/(n)_4.
Summing over ordered i!=j and k, we have
 sum J(a)=sum J(b)=(d-1) L0, sum J(a,b)=L0,
 L0=sum_i J(z_i)/[(n-1)(n)_4].
For example, the k=i terms in sum J(a) give sum J(z_i)/(nd);
the distinct triples contribute (n-2)L0. Use sum_i z_i=0 to sum
the cross terms, or average products of centered coefficient vectors
over all permutations. Consequently Cov(T_3,Q_3)=g Var(Q_3).

Order two. Write K_ij=(z_i.z_j)I-z_j z_i', Ktot=sum_i K_ii.
The same-row X_i,Y_i term of Q vanishes by antisymmetry in the
remaining two clean rows. For i<j let u_i and v_i be the two noises,
and eta_i=u_i-v_i. Expanding the other terms gives
 Q_2 = 2 sum_{i<j} eta_i' W_ij eta_j,
 W_ij=sum_{k,l} w(i,k;j,l) K_kl
     =[(d-1)K_ij+K_ji+(n-1)(K_ii+K_jj)-Ktot]/[d(d-2)].
For T_2 the coefficient matrices on u_i,u_j and u_i,v_j respectively are
 2/d [z_i z_j'-z_j z_i'],
 2/d [z_i z_j'-(z_i.z_j)I - Ktot/n].
The swapped-view counterparts are the same. By independence and equal
covariance only the component
 sum_{i<j} eta_i' (K_ij+Ktot/n) eta_j/d
contributes to covariance with Q_2. W has zero diagonal by definition
and row and column sums zero by the displayed expansion. Therefore the
Ktot/n term drops out. Use the semidefinite feature inner product
 <A,B>_V=tr(A' V B V) and sum over i<j. Split W,K into symmetric and
antisymmetric parts in TRIAL indices (equivalently transpose feature
matrices). Since W is orthogonal to row and column offsets,
 <W,K> = (d-2) ||W_sym||^2 + d ||W_skew||^2.
Indeed the sym part of W equals K_sym/(d-2) plus row and column
offsets off the diagonal, and the antisymmetric part equals K_skew/d.
The two parts are orthogonal under common V. This proves
 Var(Q_2)=16 (||W_sym||^2+||W_skew||^2),
 Cov(T_2,Q_2)=8 [(d-2) ||W_sym||^2 + d ||W_skew||^2]/d.

Thus on every order Cov(T_r,Q_r) >= (d-2)/(2d) Var(Q_r).
The correction reduces unscaled variance by at least
 g [(d-2)/d-g] Var(Q), positive when Var(Q)>0. Its order-four
component is strictly positive at rank(V)>=2 by the null formula.
Any fixed coefficient between zero and (d-2)/d gives weak dominance,
but g is the unique null minimizer within the stated estimator class.
"""
import numpy as np
from null_variance import estimate,score
from spectral_bridge import center
def lower(n):
    d=(n-1)*(n-2)
    g=(d-2)/(2*d-1)
    return g*((d-2)/d-g)
def area(x,y):
    n=x.shape[-2]
    return score(estimate(x,y),n,'area')
def order_two(z,V):
    z=center(z);n,p=z.shape;d=(n-1)*(n-2)
    k=(z@z.T)[:,:,None,None]*np.eye(p)-np.einsum('ja,ib->ijab',z,z)
    t=k[np.arange(n),np.arange(n)]
    w=((d-1)*k+k.swapaxes(0,1)+(n-1)*(t[:,None]+t[None,:])-t.sum(0))/(d*(d-2))
    w[np.arange(n),np.arange(n)]=0
    assert np.max(np.abs(w.sum(0)))<1e-9
    w=w[np.triu_indices(n,1)]
    def size(x):
        return np.sum(x*(V@x@V))
    u=size((w+w.swapaxes(-2,-1))*.5)
    v=size((w-w.swapaxes(-2,-1))*.5)
    return 16*(u+v),8*((d-2)*u+d*v)/d

