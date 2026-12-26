"""S303. Independent exact test of the smallest panels with arbitrary centred noise.

Two item coordinates x,y suffice. Examine only bidegree (2,3) of a
statistic, with trial and repeat permutations averaged. For arbitrary
vector noise independent across cells, substitute x_ir=x_i+error_ir,
similarly y, and formally average. A noise cell appearing exactly once
has zero contribution. Remaining moments with total degrees 2 through
5 can vary over a relative open set: the monomials up to degree five
are linearly independent as functions, hence their evaluations affinely
span after dropping the constant. Take a finite set spanning, together
with its negatives, and strictly positive symmetric probabilities, then
vary those weights locally with fixed first moments. Therefore the
coefficient tests are necessary as well as sufficient.

The desired response is
 P(x,y) = [ (X.X) sum Y^3 + (X.Y) sum X Y^2 - 2(Y.Y) sum X^2 Y ]/T^2
with X,Y trial centered. It is the corresponding term of F. Conversely
in an item-mean-free vector panel with ith row x_i v + y_i w and
v=e_1-1/K, w=e_2-1/K, the x^2 y^3 part of F is (K-2)/K P(x,y).
Indeed after collecting the scalar items the pair coefficients are
linear in the number of x slots in the pair, and sum to zero (the
all-equal trial contraction would be rank one). Evaluate on indicators
of distinct trials for the scalar multiple. Thus inability to estimate
P excludes a general rule for F. For necessity with arbitrary measurable
estimators use the smoothing argument in design_estimability: restrict
to that two-coordinate submodel and add independent compact smooth
zero-mean noise in each cell. A mixed Taylor jet of orders (2,3)
retains the bidegree target by scaling, and sample-shift invariance if
imposed. Universality is required over all compactly supported laws.

Orbit-sum computation. A variable is the coefficient of the *average*
of a monomial over all permutations of trials and repeats. Columns
represent orbits before expansion. After expansion group monomials
into orbits again and sum their integer coefficients. To test invariance
include a separate term for adding a formal item vector to each repeat:
the common offset has a repeat index and no trial index. For invariance
in expectation only, keep the same offset and then average over noise.
"""
from functools import lru_cache
from collections import Counter
from itertools import product,permutations
from pathlib import Path
import sympy as s
import pandas as pd
from design_estimability import rank
from trial_moment import terms

def words(n,L=5):
    def gen(z):
        if len(z)==L:
            yield z
            return
        for i in range(min(n,max(z,default=-1)+2)):yield from gen(z+(i,))
    return tuple(gen(()))
PERMS=[a+b for a in permutations(range(2))for b in permutations(range(2,5))]
def canon(v):
    p={None:-1}
    return tuple(p.setdefault(i,len(p)-1)for i in v)
@lru_cache(None)
def form(a,b):
    return min((canon(tuple(a[i]for i in p)),canon(tuple(b[i]for i in p)))for p in PERMS)

def expansions(a,b,inv):
    q=Counter()
    if inv:
        # All terms involving at least one shift must vanish. The derivative
        # (one shift factor) already implies invariance for every offset.
        for j in range(5):
            v=list(a);v[j]=None
            q[('offset',form(tuple(v),b))]+=1
    # Each factor is assigned to mean (0), noise (1) or drift (2).
    for h in product(range(2 if inv else 3),repeat=5):
        if any(t==1 for t in Counter((a[i],b[i])for i in range(5)if h[i]==1).values()):continue
        u=tuple(a[i]if h[i]!=2 else None for i in range(5))
        v=tuple(b[i]if h[i]!=0 else None for i in range(5))
        q[('mean',form(u,v))]+=1
    return q

def system(t,r,inv=True,distinct=True):
    variables=sorted(set(form(a,b)for a in words(t)for b in words(r)
        if not distinct or len(set(zip(a,b)))==5))
    rhs=Counter()
    for w,h in terms().items():
        a=tuple(i for k in [0,1]for i,e in enumerate(w)for _ in range(e[k]))
        c=t*(t-1)*(t-2)
        rhs[('mean',form(a,(None,)*5))]+=s.Rational(c*h,972*t**3)
    lookup={key:i for i,key in enumerate(rhs)}
    rows={}
    for j,(a,b)in enumerate(variables):
        for k,h in expansions(a,b,inv).items():rows[lookup.setdefault(k,len(lookup)),j]=h
    M=s.SparseMatrix(len(lookup),len(variables),rows)
    v=s.Matrix([rhs[k]for k in lookup])
    return M,v,variables,lookup

def run():
    a=[]
    for t,r in [(3,2),(3,3),(4,3),(3,4),(4,2),(5,2),(5,3)]:
        for inv,dis in [(True,True),(True,False),(False,False)]:
            M,v,keys,fields=system(t,r,inv,dis)
            d=rank(M);aug=rank(M.row_join(v))
            a.append(dict(T=t,R=r,invariant=inv,distinct=dis,terms=len(keys),constraints=M.rows,
                     rank=d,augmented=aug,possible=d==aug))
            print(t,r,inv,dis,len(keys),d,aug,d==aug,flush=True)
            if t>=4 and r>=3 or t==3 and r>=4:assert d==aug
            if r==2:assert d<aug
    z=pd.DataFrame(a)
    out=Path(__file__).resolve().parents[1]/'results/S303'
    out.mkdir(exist_ok=True)
    z.to_csv(out/'small.csv',index=False)
if __name__=='__main__':run()
