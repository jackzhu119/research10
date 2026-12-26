"""S301. Exact polynomial estimability in a symmetric fixed-design model.

Let A be an n by p real full-column-rank design. Observe X=A b+e,
where the e_i are independent with arbitrary compactly supported laws
symmetric about 0. A statistic is a measurable function with finite
expectation for every such law. One can instead allow arbitrary
centred errors without symmetry. Define y=A' x in the differential
operator indeterminates x. For d>=1, form the following polynomials
in x with total degree d:
  signal   y^g, |g|=d
  nuisance x^a y^g, |a|>0, a entirely even
(or all a with no coordinate 1 for arbitrary centred errors).
The attainable space of degree-d targets in b is the dual of the
span of the signal modulo nuisance. Pair y^g with the g derivative
of the target at the origin. No insistence on using a power of one
linear estimator. Different degrees can be treated separately.

Proof: convolve any purported statistic with a product smooth compact
even density, which is legitimate by local integrability (take uniform
errors) and preserves unbiasedness since independent sums stay in the
model. Test with e_i=h_i R_i independently, where R_i are independent
Rademachers, or in the unrestricted case take R_i=-1 or 2 with
probabilities 2/3,1/3. Differentiate the finite expectation at b=h=0.
Exactly the listed noise derivatives have nonzero factors E(R^a).
Thus the degree-d Taylor jet satisfies the finite system, even if the
original estimator was not a polynomial. Conversely if it is consistent,
use those coefficients in the homogeneous Taylor polynomial. Only
listed noise terms can survive independent averaging. The same proof
gives necessity for arbitrary smooth targets' Taylor jets. Restricting
to lines b+t v with all data shifted by A b reduces to the single
centre bound using only nonzero rows of A v and holding zero rows
noiseless. Thus measurable universally estimable targets are polynomials
(e.g. interpolate the bounded degree along each coordinate successively).
These directional necessities need not by themselves solve the system.
"""
from itertools import combinations
from functools import lru_cache
from math import gcd,lcm,prod,factorial
import sympy as sy

@lru_cache(None)
def expvec(n,d):
    if n==1:return ((d,),)
    return tuple((i,)+u for i in range(d,-1,-1)for u in expvec(n-1,d-i))

def unit(n,j):return tuple(int(i==j) for i in range(n))
def plus(u,v):return tuple(i+j for i,j in zip(u,v))

def powers(design):
    A=tuple(tuple(map(int,r))for r in design)
    n=len(A)
    @lru_cache(None)
    def power(g):
        if not any(g):return {(0,)*n:1}
        j=next(i for i,v in enumerate(g)if v)
        a=list(g);a[j]-=1
        out={}
        for v,c in power(tuple(a)).items():
            for i,r in enumerate(A):
                if r[j]:
                    b=v[:i]+(v[i]+1,)+v[i+1:]
                    out[b]=out.get(b,0)+c*r[j]
        return {b:c for b,c in out.items()if c}
    return power

def system(A,d,symmetric=True):
    n=len(A);p=len(A[0])
    columns=expvec(n,d);lookup={v:i for i,v in enumerate(columns)}
    power=powers(A)
    noise=[];signal=[]
    for m in range(d+1):
        allowed=(tuple(2*i for i in u)for u in expvec(n,m//2))if symmetric and m%2==0 else (
            () if symmetric else (u for u in expvec(n,m)if 1 not in u))
        for a in allowed:
            for g in expvec(p,d-m):
                q={lookup[plus(v,a)]:c for v,c in power(g).items()}
                (noise if m else signal).append(q)
    def stack(rows):
        return sy.SparseMatrix(len(rows),len(columns),{(i,j):x for i,r in enumerate(rows)for j,x in r.items()})
    return stack(noise),stack(signal)

def directions(A):
    n=len(A);p=len(A[0])
    if sy.Matrix(A).rank()!=p:raise ValueError('design rank')
    out={}
    for J in combinations(range(n),p-1):
        b=sy.Matrix([A[i]for i in J])if J else sy.zeros(0,p)
        u=b.nullspace()
        if len(u)!=1:continue
        v=u[0]
        w=v*lcm(*(int(t.q)for t in v))
        k=gcd(*(int(t)for t in w))
        s=1 if next(t for t in w if t)>0 else -1
        w=tuple(s*int(t)//k for t in w)
        out[w]=sum(int(anyvalue!=0)for anyvalue in sy.Matrix(A)*sy.Matrix(w))
    return out

def directional(A,d,symmetric=True):
    p=len(A[0]);idx={v:i for i,v in enumerate(expvec(p,d))}
    rows=[]
    for w,s in directions(A).items():
        k=2**s if symmetric else s+1
        if k>d:continue
        a=powers([[v]for v in w])((k,))
        for u in expvec(p,d-k):rows.append({idx[plus(t,u)]:c for t,c in a.items()})
    return sy.SparseMatrix(len(rows),len(idx),{(i,j):x for i,r in enumerate(rows)for j,x in r.items()})

def rank(M):
    # Exact fraction-free reduction over the integers, not numerical SVD.
    if not M.rows or not M.cols:return 0
    dm=M.to_DM()
    if getattr(dm.domain,'is_ZZ',False):
        rep=dm.to_dense().rep
        if hasattr(rep,'rep')and hasattr(rep.rep,'rank'):
            return int(rep.rep.rank())
    return len(dm.rref_den()[2])

def dimension(A,d,symmetric=True):
    E,H=system(A,d,symmetric)
    pred=directional(A,d,symmetric)
    r=rank(E)
    t=rank(E.col_join(H))
    s=H.rows-rank(pred)
    allowed=t-r
    assert 0<=allowed<=s
    return dict(degree=d,terms=H.rows,estimable=allowed,directional=s,gap=s-allowed,
                columns=E.cols,noise=E.rows,noise_rank=r,augmented=t)

def example(A,d,symmetric=True):
    """All constraints, plus one representative system solution per target."""
    E,H=system(A,d,symmetric)
    p=len(A[0]);n=len(A)
    e=sy.Matrix.hstack(*E.nullspace())if E.rows else sy.eye(H.cols)
    if not e.cols:return [],[]
    targets=H*e
    piv=targets.rref()[1]
    x=sy.symbols('x:'+str(n));b=sy.symbols('b:'+str(p))
    def poly(z,a):return sum(c*prod(v**i/factorial(i)for i,v in zip(alpha,z))
                         for alpha,c in zip(expvec(len(z),d),a)if c)
    stats=[poly(x,e[:,j])for j in piv]
    return [poly(b,targets[:,j])for j in piv],stats
