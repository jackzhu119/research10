"""S315. A deletion criterion for universal unbiased AREA in any linear design.

Y contains n independent row vectors in R^p with means A Θ. Interest is
e2((C Θ)'(C Θ)), allowing nuisance parameters and any fixed normalization
in C. Errors are centered and otherwise arbitrary, even heteroscedastic.
Require unbiasedness for all coefficient matrices and all such noise
laws with finite support. Assume p>=2 and rank(C)>=2. Write

   loss(S)=rank([A_without_S ; C])-rank(A_without_S).

THEOREM. An estimator exists iff loss(empty)=0, loss(S)=0 for every
singleton, and loss(S)<=1 for every set of at most three observations.
There need not be two disjoint designs estimating C. The estimator below
uses only first absolute moments. A rank test answers an existence
question. It does not protect against very poor conditioning.

Necessity. loss(S) is the dimension of the image under C of the null
space after deleting S. If positive, vary the coefficients along one
such direction in one output coordinate. Take fixed background with
an independent target vector in another coordinate. The area, a sum
of squares of all two-row two-column minors, then has degree two in
the scalar variation. If loss>=2, vary two independent directions in
separate coordinates to force degree four. For each affected row use
two fixed endpoint observations with common mixing parameter t. Nothing
outside S changes. Under these independent distributions any expectation
is polynomial in t of degree <=|S|, proving the obstructions.

Sufficiency. Regard A as rows a_i in their span V. Remove coloops, rows
outside the span of all the others. Their directions split off in a
direct sum and do not enter C by singleton estimability. This leaves a
coloop-free row system. Take a matrix N whose columns span ker(A').
Two remaining indices have dependent rows in N exactly when deleting
both lowers the row rank of A, by the rank-nullity formula. Its nonzero
rows partition into parallel classes S (series classes of the original
configuration). A pair from different classes is 'good': its complement
still spans V.

The target 2-vectors all lie in the span G of a_i wedge a_j on good
pairs. To see this, fix a class S, write V_- for the span outside S,
and project to V/V_-. The rows of S there have precisely one linear
relation with every coefficient nonzero: the restrictions to S of
all relations have dimension one and no zero row. Drop any one index
o of S to obtain a basis. If two target rows have independent images
there, two basis coordinates i,j have a nonsingular two-by-two minor.
Deleting i,j,o loses at least two target dimensions, a contradiction.
Thus every target wedge vanishes in this quotient. To conclude, expand
a target wedge in all row pairs. Terms crossing classes already lie
in G. The sum internal to S alone must vanish on projection. In
span(S) this means it belongs to
   (span(S) intersect V_-) wedge span(S)
by the kernel of the exterior projection. Express the first factor
using other classes. This puts the entire sum in G. Apply to each S.

For every target row pair, expand its coefficient wedge in good pairs.
Estimate the corresponding response wedge linearly from those physical
pairs. For each good pair use a second estimate of the SAME target wedge
from the remaining observations by an unbiased linear fit followed by
the minor. Wedges kill repeated occurrences of one vector, so this
second estimate is unbiased. The first pair and the complement are
independent. Dot products of their response wedges therefore average
to the required squared norm. Sum over target pairs. This construction
generalizes the leave-out idea for estimating quadratic forms (see e.g.
Kline, Saggio and Solvsten, 10.3982/ECTA16410). No evaluation labels,
signal estimates, scalar noise thresholds or residual distributions
enter the rank tests.
"""
from itertools import combinations
import numpy as np

def pairs(n):
    return list(combinations(range(n),2))
def exterior(A):
    """Matrix of all second minors."""
    i,j=np.triu_indices(A.shape[0],1);k,l=np.triu_indices(A.shape[1],1)
    return A[np.ix_(i,k)]*A[np.ix_(j,l)]-A[np.ix_(j,k)]*A[np.ix_(i,l)]
def actual(M):
    z=M.swapaxes(-1,-2)@M
    return (z.trace(axis1=-2,axis2=-1)**2-(z*z).sum((-2,-1)))*.5
def rank(x):return int(np.linalg.matrix_rank(x)) if x.size else 0
def loss(A,C,drop):
    h=np.delete(A,list(drop),axis=0)
    return rank(np.vstack([h,C]))-rank(h)
def check(A,C):
    if rank(C)<2:raise ValueError('zero target')
    n=len(A)
    for s in range(min(3,n)+1):
        for u in combinations(range(n),s):
            if loss(A,C,u)>int(s>1):return False,u
    return True,None

def certificate(A,C):
    """Exact rational series classes, including corner cases. Integer arrays."""
    from sympy import Matrix,zeros
    A=Matrix(np.asarray(A).tolist());C=Matrix(np.asarray(C).tolist())
    if C.rank()<2:raise ValueError('zero target')
    if A.col_join(C).rank()!=A.rank():return False,[]
    v=A.T.nullspace()
    N=Matrix.hstack(*v)if v else zeros(A.rows,0)
    groups={};singles=[]
    for i in range(A.rows):
        q=list(N.row(i));b=next((x for x in q if x),None)
        if b is None:singles.append(i)
        else:groups.setdefault(tuple(x/b for x in q),[]).append(i)
    def deficit(u):
        g=A.extract([i for i in range(A.rows)if i not in u],list(range(A.cols)))
        return g.col_join(C).rank()-g.rank()
    if singles and deficit(singles)>0:return False,singles
    for s in groups.values():
        if len(s)>=3 and deficit(s)>1:return False,s
    return True,list(groups.values())
def prepare(A,C):
    """Compile weights once. For moderate, well-conditioned designs.

    The second fit needs only preserve C, including when unused nuisance
    parameters have disappeared with a deleted row. This admits a superset
    of the 'good' pairs used to prove existence.
    """
    A=np.asarray(A,float);C=np.asarray(C,float)
    if rank(C)<2:raise ValueError('zero target')
    if loss(A,C,()):raise ValueError('not identified')
    P=pairs(len(A))
    good=[h for h,u in enumerate(P)if loss(A,C,u)==0]
    e=exterior(A)[good]
    target=exterior(C)
    B=np.linalg.lstsq(e.T,target.T,rcond=None)[0]
    if not np.allclose(B.T@e,target,atol=1e-9,rtol=1e-9):raise ValueError('no disjoint representation')
    # Verify deletion as well, because numerical tolerance could mask
    # violations in a scaled model.
    ok,witness=check(A,C)
    if not ok:raise ValueError(('deletion obstruction',witness))
    fits=[]
    for i,h in enumerate(good):
        a,b=P[h];keep=np.delete(np.arange(len(A)),[a,b])
        L=C@np.linalg.pinv(A[keep])
        if not np.allclose(L@A[keep],C,atol=1e-9,rtol=1e-9):raise ArithmeticError('conditioning')
        fits.append((a,b,keep,L,B[i]))
    return fits
def evaluate(fits,Y):
    Y=np.asarray(Y,float)
    out=np.zeros(Y.shape[:-2])
    for a,b,h,L,B in fits:
        z=L@Y[...,h,:]
        s=np.einsum('...jp,...p->...j',z,Y[...,a,:])
        t=np.einsum('...jp,...p->...j',z,Y[...,b,:])
        i,j=np.triu_indices(len(L),1)
        out+=((s[...,i]*t[...,j]-s[...,j]*t[...,i])@B)
    return out
def split(A,C):
    """Small design exhaustive two-way partition check."""
    q=rank(C)
    for s in range(q,len(A)//2+1):
        for u in combinations(range(len(A)),s):
            if not loss(A,C,u)and not loss(A,C,np.setdiff1d(np.arange(len(A)),u)):return u
    return None

def contexts(first,second):
    """Paired schedule Y=signal(item)+effect(context,view), within-component contrasts."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    x=np.unique(first,return_inverse=True,axis=0)[1].ravel()
    y=np.unique(second,return_inverse=True,axis=0)[1].ravel()+x.max()+1
    n=len(x);m=y.max()+1
    p=np.eye(n);A=np.block([[p,np.eye(m)[x]],[p,np.eye(m)[y]]])
    e=coo_matrix((np.ones(n),(x,y)),shape=(m,m))
    _,c=connected_components(e,directed=False)
    v=c[x];P=(v[:,None]==v).astype(float)
    C=np.hstack([p-P/P.sum(1,keepdims=True),np.zeros((n,m))])
    return A,C

