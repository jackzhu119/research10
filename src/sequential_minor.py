"""S327/S328. Sequential contrasts for random, complete, unrepeated orders.

The estimand is P Z, the centered fixed n by p direct response. A new
permutation pi of all labels is uniform given pre-run history. At t the
reading is z_{pi[t]}+B_t. Start with a predictable additive B_t, any
function of past assignments and independent external randomness. It
can encode arbitrary time drift, lagged items, past outcomes, colored
noise and a fitted forecast subtracted before use. Equivalently in the
no-look-ahead case assume uniform next draws conditional on all history
and a conditional mean z_i+b_t given that draw, with predictable b_t.
For look-ahead h allow B_t to depend also on the NEXT h identities
(excluding the current one). In this case use the external-randomness
form with no other dependence on the fresh order. Assume existence of
the expectations used. Arbitrary item-by-history interactions, leaking
information about later items or assignment-dependent selection do not
satisfy these conditions.

For eligible t let u_t be the current one-hot minus the average one-hot
strictly after t+h. For a list of k fixed positions separated by MORE
than h with at least one position after the final guard, form the outer
product of the ordered wedges of the u's and of their readings. Its
expectation is the kth compound of P Z divided by C(n-1,k). Thus average
over all admissible lists and multiply by this number. For h=0 the sum
is just the compound of X=sum_t u_t Y_t'. Each pass can be conditional
on previous ones. Cross a pair of independent fresh orders by a Frobenius
inner product of these estimated compounds to estimate e_k(Z' P Z).
Re-use of the same random sequence is not a fresh order.

Proof. For an m-subset S, let P_S be the orthogonal projector onto
contrasts supported within S. The mean of compound_k(P_S) for uniform S
is C(m-1,k)/C(n-1,k) times compound_k(P). This follows by expanding the
entries in oriented boundaries of (k+1)-subsets: C_k(P_S) is 1/m times
the sum over J subset S of d_J d_J', where d_J has alternating +/-1
entries on the k-faces of J. Indeed matching k-subsets have diagonal
1-k/m, those differing by one index have the corresponding signed 1/m,
and all other entries vanish. Each J is included with the same probability.

Induct over selected positions, conditional on any past. If any initial
positions are skipped, or the h following identities guarded, condition on
them. Among r remaining labels S the selected i is uniform, the tail is
a fresh permutation of T=S minus i. Put v=e_i-mean_S e, so u=r v/(r-1).
The future wedge expectation is C_{k-1}(P_T Z)/C(r-2,k-1). When wedged
with u, P_T can be replaced by P_S: their difference projects on v.
The predictable term cancels by averaging u over i. The mean of u z_i'
is P_S Z/(r-1). Inserting this mean into the other k-1 factors of P_S Z
gives k C_k(P_S Z)/(r-1) by multilinearity. Divide by C(r-2,k-1), then
average the skipped/guarded identities using the projection identity.
For k=1 use the empty exterior power. Conditional statements presuppose
the stated randomization, not mere uniqueness of displayed orders.

Without look-ahead, u_t form an orthogonal basis of the centered item
space with squared norm r/(r-1) at r remaining. The coefficient of P Z
on u_t is z_i-mean_S z. The exact squared matrix error is the sum of
r/(r-1) ||Y_t-c_t-z_i+mean_S z||^2. Thus the best predictable control
for matrix loss is E[Y_t | history], not necessarily best for higher
minors. Omitting the first slot and using it as a common baseline gives
exact invariance to constant shifts with the same normalization for
any k<=n-2. An individual realization is not an estimate conditional
on its own permutation.
"""
from itertools import combinations
from math import comb
from functools import lru_cache
import numpy as np

def capacity(n,h):
    if h<0 or n<1 or int(h)!=h:raise ValueError('invalid horizon')
    return (n-1)//(h+1)
def admissible(n,h,k,start=0):
    if k<1 or capacity(n-start,h)<k:raise ValueError('insufficient positions')
    return np.array(list(combinations(range(start,n-1-h*k),k)))+h*np.arange(k)
def order(pi):
    pi=np.asarray(pi)
    if pi.ndim!=1 or pi.dtype.kind not in 'iu' or not np.array_equal(np.sort(pi),np.arange(len(pi))):
        raise ValueError('not a complete permutation')
    return pi
def contrasts(pi,h=0,start=0):
    pi=order(pi);n=len(pi)
    if start<0 or capacity(n-start,h)<1:raise ValueError('no eligible slot')
    a=np.arange(start,n-1-h)
    V=(np.arange(n)[:,None]>a+h)
    U=np.eye(n)[:,a]-V/V.sum(0)
    return U[np.argsort(pi)]
def matrix(pi,Y,c=0.,anchor=False):
    """The guard-free one-pass matrix. Y is ordered by time."""
    pi=order(pi);n=len(pi)
    r=np.asarray(Y,float)-c
    if len(r)!=n:raise ValueError('length')
    if anchor:r=r-r[:1]
    return contrasts(pi,start=int(anchor))@r[int(anchor):-1]
def compound(X,k):
    """General batch compound for small cases."""
    if k>min(X.shape[-2:])or k<1:raise ValueError('rank bound')
    a=np.array(list(combinations(range(X.shape[-2]),k)))
    b=np.array(list(combinations(range(X.shape[-1]),k)))
    return np.linalg.det(X[...,a[:,None,:,None],b[None,:,None,:]])
def explicit(pi,Y,k,h=0,start=0,first=False):
    """Small problems or verification only. Sum all allowed rank-one terms."""
    pi=order(pi);n=len(pi)
    U=contrasts(pi,h,start)
    ix=admissible(n,h,k,start)
    if first:ix=ix[:1]
    A=compound(U.T[ix-start],k)[:,0]
    B=compound(Y[ix],k)[:,0]
    return A.T@B*(comb(n-1,k)/len(ix))
@lru_cache(None)
def nearby(n,h):
    a,b=np.triu_indices(n,1)
    return a[b-a<=h],b[b-a<=h]
def recipe(pi,Y,h=0,start=0):
    """Implicit first and second compound estimators. Time-ordered readings."""
    pi=order(pi);n=len(pi)
    if len(Y)!=n or capacity(n-start,h)<2:raise ValueError('panel or order')
    U=contrasts(pi,h,start)
    W=np.asarray(Y,float)[start:n-1-h]
    X=U@W
    a,b=nearby(len(W),h)
    count=comb(len(W),2)-len(a)
    assert count==comb(n-start-1-2*h,2)
    return dict(X=X,U=U,W=W,a=a,b=b,f1=(n-1)/len(W),f2=comb(n-1,2)/count)
def pairing(Z):
    return (np.trace(Z)**2-np.einsum('ij,ji->',Z,Z))*.5
def near_full(A,X):
    if not len(A['a']):return 0.
    a,b=A['a'],A['b']
    M=(A['U'].T@X)@A['W'].T
    return np.sum(M[a,a]*M[b,b]-M[a,b]*M[b,a])
def near_near(A,B):
    if not len(A['a'])or not len(B['a']):return 0.
    a,b=A['a'][:,None],A['b'][:,None]
    c,d=B['a'][None,:],B['b'][None,:]
    H=A['U'].T@B['U']
    T=A['W']@B['W'].T
    return np.sum((H[a,c]*H[b,d]-H[a,d]*H[b,c])*(T[a,c]*T[b,d]-T[a,d]*T[b,c]))
def cross(A,B):
    X=A['X'];Y=B['X']
    if X.shape!=Y.shape:raise ValueError('incompatible panels')
    M=X.T@Y
    return np.array([np.trace(M)*A['f1']*B['f1'],(pairing(M)-near_full(A,Y)-
        near_full(B,X)+near_near(A,B))*A['f2']*B['f2']])

