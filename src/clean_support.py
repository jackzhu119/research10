"""S346. Can a transition contrast rule out identity reuse and lower-order terms?

A row is (a,b,c,d): previous target and irrelevant symbol, current
target and irrelevant symbol, all mapped to a common alphabet. Permit
arbitrary conditional means on EVERY transition with a cross-trial
match. On the other (clean) transitions assume the mean equals

  theta * 1[a=b] 1[c=d] + sum_i g_i(all letters except i).

The arbitrary functions cover lower-order feature interactions. An
unrestricted four-way alternative is inseparable from theta. All
findings depend on which identities are equated across trials, and
causal attribution would require independent design information.

Identification requires and suffices that clean weights have all
three-letter margins zero and scalar product one with the displayed
term. Necessity for arbitrary estimators follows because otherwise the
term lies in the nuisance span (identical laws at two theta's).
An explicit counterexample can be scaled inside binary probabilities.
A weighted residual of the displayed term against the margin design,
normalized to unit response, minimizes sum w_i^2/p_i under positive
observation masses p_i. This is a precision calculation in an independent
equal-variance sampling model, not the actual variance of dependent
trial estimates. Use participant-level comparisons on real records.

On full q-letter support a contrast exists iff q>=4. Fewer letters
cannot realize two incongruent displays without reusing a letter.
For q>=4 take the four-cell difference, uniform within each clean
congruency cell. Each three-letter marginal is zero by symmetry:
one display remains complete and the lone symbol of the other is
uniform on the complement regardless of its match. Thus every
g_i cancels. Averaging any feasible rule over label permutations
recovers exactly these weights; they minimize the equal-mass
squared norm. With arbitrary support, a clean factorial rectangle
suffices but is not necessary. Even the presence of four congruency
cells without the requisite margins is insufficient.

If allocation probabilities can be designed under the independent
equal-variance model, Cauchy-Schwarz gives optimal p_i proportional
to |w_i| and cost ||w||_1^2 >=16: each of the four congruency cells
must sum to its alternating sign. Equality iff a sign-compatible rule
is available. Testable as nonnegative linear feasibility. This is a
design option only, not an assumption of known historical allocations.
"""
from itertools import product,combinations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import lstsq
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr
from scipy.optimize import linprog

def clean(x):
    a,b,c,d=np.asarray(x).T
    return (a!=c)&(a!=d)&(b!=c)&(b!=d)
def full(q):
    x=np.array(list(product(range(q),repeat=4)),int)
    return x[clean(x)]
def codes(x):
    a,b,c,d=x.T
    return 2*(a==b)+(c==d).astype(int)
def design(x):
    assert x.ndim==2 and x.shape[1]==4 and clean(x).all()
    n=len(x);idx=[];offset=0
    for j in range(4):
        _,k=np.unique(np.delete(x,j,axis=1),return_inverse=True,axis=0)
        k=k.ravel();idx.extend((k+offset).tolist());offset+=k.max()+1
    return coo_matrix((np.ones(n*4),(np.tile(np.arange(n),4),idx)),shape=(n,offset)).tocsr()
def target(x):return (codes(x)==3).astype(float)
def simple(x,p=None):
    c=codes(x)
    w=np.ones(len(c))if p is None else np.asarray(p,float)
    W=np.bincount(c,weights=w,minlength=4)
    if not np.all(W>0):return None
    return w*np.array([1,-1,-1,1])[c]/W[c]
def verify(x,w):
    H=design(x)
    np.testing.assert_allclose(H.T@w,0,atol=1.e-8)
    np.testing.assert_allclose(np.bincount(codes(x),weights=w,minlength=4),[1,-1,-1,1],atol=1.e-8)

def fit(x,p=None):
    x=np.asarray(x)
    if not len(x)or len(set(codes(x)))<4:return None
    if len(np.unique(x,axis=0))!=len(x):raise ValueError('aggregate duplicate cells first')
    A=design(x);y=target(x)
    v=np.ones(len(x))if p is None else np.asarray(p,dtype=float)
    if not np.all(v>0)or v.shape!=y.shape:raise ValueError('mass')
    s=np.sqrt(v/v.sum())
    B=A.multiply(s[:,None]).tocsr()
    if max(B.shape)<1000:
        beta=lstsq(B.toarray(),s*y,cond=1.e-11,lapack_driver='gelsd')[0]
    else:
        r=lsmr(B,s*y,atol=1.e-13,btol=1.e-13,maxiter=10*max(B.shape))
        if r[1]not in (1,2,4,5):raise ArithmeticError('check conditioning')
        beta=r[0]
    residual=s*y-B@beta
    f=residual@residual
    if f<1.e-20:return None
    w=s*residual/f
    verify(x,w)
    return w
def minimum_cost(x):
    if not len(x):return None
    H=np.c_[design(x).toarray(),target(x)]
    res=linprog(np.ones(2*len(x)),A_eq=np.c_[H.T,-H.T],
       b_eq=np.r_[np.zeros(H.shape[1]-1),1.],method='highs')
    if res.status==2:return None
    if not res.success:raise ArithmeticError(res.message)
    a,b=np.split(res.x,2);w=a-b
    verify(x,w);assert np.linalg.norm(w,ord=1)>=4-1.e-8
    return w
def rectangle(x):
    if not len(x):return False
    d=set(map(tuple,x))
    for axes in product(*(tuple(combinations(np.unique(t),2))for t in x.T)):
        if not all(p in d for p in product(*axes)):continue
        # The rectangular alternating contrast must see both matches.
        if set(axes[0])&set(axes[1])and set(axes[2])&set(axes[3]):return True
    return False
def cycle():
    e=[(0,0),(0,1),(1,1),(1,2),(2,2),(2,0)]
    return np.array([a+b for a in e for b in product([3,4],repeat=2)])
