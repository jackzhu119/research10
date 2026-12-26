"""S323. Minimum null variance via a design-only tensor inverse.

Let rows of A give the means of independent vector readings Y_i as A Z.
Write B for prescribed additive nuisance shifts (e.g. batch indicators).
The clean target is a homogeneous polynomial of degree d in Z, with its
unique symmetric coefficient tensor F. Put event indices before feature
indices, using ordered slots so both kinds of slots are permuted together.
For each fixed ordered list of feature indices let

    H = {t : t vanishes at repeated event indices,
              contraction with B' on every single slot gives zero},
    L = (A')^{tensor d} restricted to H.

A multiaffine estimator, exactly invariant to every B shift, exists iff
each event slice f of F belongs to range(L). Its homogeneous minimum-norm
coefficient slice is L^+ f. All constraints commute with simultaneous
slot permutations, as does the inverse, so the tensor is symmetric.
Indeed, distinct supports are precisely multiaffinity per vector reading.
Differentiating an invariant polynomial in arbitrary B directions gives
the individual annihilations by polarization and joint symmetry, and
conversely they imply exact invariance. Independently substituting the
means gives L. Constraints separate by total degree. If B is omitted,
nuisance means must still be retained as columns of the complete A.

At zero means with independent centered errors of common covariance V,
variance is d! times the norm squared with the event metric I and feature
metric V^{tensor d}. Only matching event sets contribute, one term for
each slot matching. Coefficient differences are in ker L on every event
slice, hence orthogonal even across different feature slices to L^+ f.
Lower degrees are orthogonal as well. This proves a common minimizer for
ALL V and centered error laws with these covariances, over multiaffine
unbiased estimators with the stated invariance. Positive definite V gives
uniqueness. The argument also works under known proportional covariances
v_i V by replacing the event metric with (diag v)^{tensor d}. At a pure
B shift the same result holds by realized invariance.

Without requiring realized shift invariance the lower bound extends to
all universally unbiased estimators at any independent centered product
law with those nonsingular covariances and finite estimator variance.
For each event choose a bounded centered score s_i(Y_i) with
E[Y_i s_i']=I, obtained by truncating and recentering Y_i and inverting
its cross moment. Multiply each law by 1+s_i' (A Z)_i for small Z.
This exactly sets its mean. The expected estimator under that product
is a multiaffine polynomial in these means, equal to the required target
on an open set of Z. Taking truncation limits in L2, the scores converge
to V^{-1} Y_i. Independence and finite estimator variance imply convergence
of each coefficient. The resulting polynomial gives the estimator's
projection on the mutually orthogonal spaces of products of one linear
coordinate per event. Its degree d part is feasible for B empty. Projection
cannot increase variance. This last argument does not impose a realized
shift constraint on a general nonlinear estimator's projection.

For area the feature part is made of three pairings; L^+ acts only on
event slots. The pairing weights on each four-event support sum to zero
since the clean polynomial vanishes on scalar data. At identity covariance
and p>=2 the pairing Gram is (p^2-p) I + p 11', so one minimizes the sum
of squared coefficients after removing the symmetric component. For any
common V the same factor is (tr V^2)^2-tr V^4. Grouping equal coefficients
under design symmetries is lossless by uniqueness at V=I. The code below
uses integer constraints, orbit weights and an optional rational certificate.
"""
from collections import Counter,defaultdict
from itertools import combinations,product
from functools import lru_cache
from math import lcm
import numpy as np
import scipy.linalg

def quad(i,j,k,l):
    if i>j:i,j=j,i
    if k>l:k,l=l,k
    return (i,j,k,l)if (i,j)<=(k,l)else (k,l,i,j)
def pairings(q):
    i,j,k,l=q
    yield (i,j,k,l)
    yield (i,k,j,l)
    yield (i,l,j,k)
def system(n,s):
    """n items. s rows of crossed grid or zero for ordinary two views."""
    if s:
        t=n//s
        if n!=s*t:raise ValueError('shape')
        batch=np.r_[np.arange(n)//t,s+np.arange(n)%t]
    else:batch=np.arange(2*n)//n
    return np.arange(2*n)%n,batch
def generators(n,s):
    def swap(h):
        for i in range(h-1):
            v=np.arange(h);v[i],v[i+1]=i+1,i
            yield v
    if s:
        a=np.arange(n).reshape(s,n//s)
        for p in swap(s):
            v=a[p].ravel();yield np.r_[v,v+n]
        for p in swap(n//s):
            v=a[:,p].ravel();yield np.r_[v,v+n]
        if s*s==n:
            v=a.T.ravel();yield np.r_[v+n,v]
    else:
        for v in swap(n):yield np.r_[v,v+n]
        yield np.r_[n:2*n,0:n]
def orbits(n,s):
    """Connected components under group generators on pairing monomials."""
    gen=[x.tolist()for x in generators(n,s)]
    which={};multiplicity=[]
    for subset in combinations(range(2*n),4):
        for key in pairings(subset):
            if key in which:continue
            r=len(multiplicity);q=[key]
            which[key]=r
            for i,j,k,l in q:
                for g in gen:
                    w=quad(g[i],g[j],g[k],g[l])
                    if w not in which:which[w]=r;q.append(w)
            multiplicity.append(len(q))
    return which,np.asarray(multiplicity)
def target(n):
    """Clean dot-product coefficients for n^3 e2 of covariance, from triples."""
    y=Counter()
    for t in combinations(range(n),3):
        for i in t:
            j,k=[q for q in t if q!=i]
            y[quad(j,j,k,k)]+=1;y[quad(j,k,j,k)]-=1
            y[quad(i,i,j,k)]-=2;y[quad(i,j,i,k)]+=2
    return y
def clean_constraints(n,s,which,invariant=True):
    item,batch=system(n,s)
    out=defaultdict(Counter)
    y=target(n)
    for (i,j,k,l),cid in which.items():
        out[('sum',*sorted((i,j,k,l)))][cid]+=1
        if invariant:
            out[quad(item[i],item[j],item[k],item[l])][cid]+=1
            for a,b,c,d in [(i,j,k,l),(j,i,k,l),(k,l,i,j),(l,k,i,j)]:
                out[('d',batch[a],b,c,d)][cid]+=1
        else:
            for a,b,c,d in product(*[(item[v],n+batch[v])for v in (i,j,k,l)]):
                out[quad(a,b,c,d)][cid]+=1
    # The absence of a required monomial gives an inconsistent zero row.
    for h in y:out[h]
    rows={tuple(sorted(v.items()))+(('rhs',y[t]),)for t,v in out.items()}
    C=np.zeros((len(rows),1+max(which.values())),dtype=np.int64)
    b=np.zeros(len(rows),dtype=np.int64)
    for i,w in enumerate(sorted(rows,key=str)):
        for h,t in w[:-1]:C[i,h]=t
        b[i]=w[-1][1]
    return C,b
def minimum(C,b,m,exact=False):
    """Use a numerical row basis. Exact full feasibility and KKT suffice."""
    _,r,p=scipy.linalg.qr(C.T.astype(float),mode='economic',pivoting=True)
    rank=int(np.linalg.matrix_rank(r))
    h=p[:rank]
    if exact:
        import flint
        M=flint.fmpq_mat
        V=M(C[h].tolist())
        U=V.transpose()
        for i,v in enumerate(m):
            for j in range(rank):U[i,j]/=int(v)
        z=(V*U).solve(M(b[h].reshape(-1,1).tolist()))
        w=U*z
        if M(C.tolist())*w!=M(b.reshape(-1,1).tolist()):raise ValueError('infeasible')
        if M(np.diag(m).tolist())*w!=V.transpose()*z:raise ArithmeticError('stationarity')
        coeff=[w[i,0]for i in range(len(m))]
        cost=sum(int(d)*t*t for d,t in zip(m,coeff))
        return np.array([float(t)for t in coeff]),rank,str(cost),[str(v)for v in coeff]
    v=np.sqrt(m)
    x=np.linalg.lstsq(C[h]/v,b[h],rcond=None)[0]/v
    if np.max(abs(C@x-b))>1.e-8:raise ValueError('infeasible')
    return x,rank,'',[]
@lru_cache(None)
def solve(n,s,invariant=True,exact=False):
    which,m=orbits(n,s)
    C,b=clean_constraints(n,s,which,invariant)
    x,r,cost,w=minimum(C,b,m,exact)
    labels=np.asarray(list(which),dtype=np.int32)
    j=np.asarray(list(which.values()),dtype=np.int32)
    return labels,x[j]/n**3,dict(events=2*n,terms=len(j),orbits=len(x),rows=len(C),rank=r,
              freedom=len(x)-r,cost_scaled=cost,norm=float((x*x)@m/n**6),
              max_error=float(np.max(abs(C@x-b)))),w
def evaluate(W,labels,w):
    """Quadratic form on the upper triangle of the observed Gram."""
    i,j,k,l=labels.T
    g=W@W.swapaxes(-2,-1)
    return (g[...,i,j]*g[...,k,l])@w
def quadratic(labels,w):
    """Compact symmetric matrix for repeated or batched evaluations."""
    n=1+labels.max()
    a,b=np.triu_indices(n,1)
    index=np.zeros((n,n),int);index[a,b]=np.arange(len(a))
    i,j,k,l=labels.T
    X=np.zeros((len(a),len(a)))
    X[index[i,j],index[k,l]]=w
    return (a,b),(X+X.T)*.5
def batch(W,Q):
    (a,b),M=Q
    x=(W@W.swapaxes(-2,-1))[...,a,b]
    return np.sum((x@M)*x,axis=-1)

